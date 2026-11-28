"""R4: Wan 2.1 VACE 1.3B as a frame editor (plan docs/plans/2026-11-27-wan-vace-editing.md).

Task encoding: a 5-frame clip [source, target x4] -> 2 latent frames (Wan's causal VAE: frame 0 alone, then groups of 4).
VACE context: frame 0 = source with mask 0 (kept); frames 1-4 = source outside the editable region R, the change rendering
inside R, mask = R. The prediction is the last decoded frame.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from twigs.edit.evaluate import warp_object
from twigs.edit.labels import render_pose
from twigs.edit.train import supplied_target_box

N_FRAMES, SIZE, MAX_TXT = 5, 512, 512
WAN_REPO = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"


def _dil(m, px):
    return F.max_pool2d(m.float(), 2 * px + 1, 1, px) > 0


def edit_region(src_m, tgt_m, b, pres, dil=16, dil_none=48):
    """Pixel-level editable region (B,1,512,512) from SUPPLIED information only (cf. twigs.edit.train.change_region)."""
    dev = src_m.device
    pres = pres.to(dev)
    tbox, ok = supplied_target_box(b, pres)
    g = torch.arange(SIZE, device=dev).float() + 0.5
    boxm = ((g[None, None, :] >= tbox[:, 0, None, None]) & (g[None, None, :] <= tbox[:, 2, None, None]) &
            (g[None, :, None] >= tbox[:, 1, None, None]) & (g[None, :, None] <= tbox[:, 3, None, None]))[:, None]
    boxm = boxm & ok.view(-1, 1, 1, 1)
    tgt = tgt_m[:, None] & pres[:, 0].view(-1, 1, 1, 1)
    has_t = (pres[:, 0] | pres[:, 1] | pres[:, 2]).view(-1, 1, 1, 1)
    src = src_m[:, None]
    return torch.where(has_t, _dil(src, dil) | _dil(tgt | boxm, dil), _dil(src, dil_none)), tbox, ok


def build_context(src_u8, src_m, tgt_m, b, pres, device="cpu"):
    """-> video (B,3,5,512,512) in [-1,1], mask (B,1,5,512,512) in {0,1}, region R (B,1,512,512) bool, all on `device`.
    src_u8 (B,3,512,512) uint8 CPU; src_m/tgt_m (B,512,512) bool CPU; b: EditStore batch (CPU); pres (B,4) bool CPU.
    Region dilation runs on `device` (a 97x97 max-pool is seconds on CPU); the object warp is PIL on CPU."""
    B = src_u8.shape[0]
    bd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items() if k in ("tgt_mask128", "tgt_box", "kp")}
    R, tbox, ok = edit_region(src_m.to(device), tgt_m.to(device), bd, pres)
    tbox, ok = tbox.cpu(), ok.cpu()
    srcf = src_u8.to(device).float() / 127.5 - 1
    ctrl = torch.where(R, torch.zeros_like(srcf), srcf)                        # grey (0) = "fill this in"
    Rc = R.cpu()
    for i in range(B):
        if (pres[i, 0] or pres[i, 1]) and ok[i]:                               # appearance hint: warped source object
            w_img, w_m = warp_object(src_u8[i], src_m[i].numpy(), b["src_box"][i], tbox[i])
            show = (tgt_m[i] if pres[i, 0] else torch.from_numpy(w_m)) & Rc[i, 0]
            ctrl[i][:, show.to(device)] = w_img.to(device).float()[:, show.to(device)] / 127.5 - 1
        if pres[i, 2] and bool(b["has_pose"][i]):                              # VACE-native pose rendering on top
            sk = torch.from_numpy(render_pose(b["kp"][i].numpy())).permute(2, 0, 1).to(device)
            on = (sk.sum(0) > 0) & R[i, 0]
            ctrl[i][:, on] = sk.float()[:, on] / 127.5 - 1
    video = torch.stack([srcf] + [ctrl] * (N_FRAMES - 1), 2)
    mask = torch.stack([torch.zeros_like(R)] + [R] * (N_FRAMES - 1), 2).float()
    return video, mask, R


def stay_context(video, src_u8, src_m, R):
    """'Nothing moved' negative for motion guidance: same region R, but the source object is shown where it already
    is (rest of R grey). Guiding away from it, v + s*(v(ctx) - v(stay)), counters the video prior's copy-the-source mode."""
    srcf = src_u8.to(video.device).float() / 127.5 - 1
    hole = R & ~src_m.to(R.device)[:, None]
    neg = torch.where(hole, torch.zeros_like(srcf), srcf)
    return torch.stack([video[:, :, 0]] + [neg] * (video.shape[2] - 1), 2)


def target_clip(src_u8, tgt_u8):
    s, t = src_u8.float() / 127.5 - 1, tgt_u8.float() / 127.5 - 1
    return torch.stack([s] + [t] * (N_FRAMES - 1), 2)


def unshuffle_mask(mask, patch=2, s=8, t=4):
    """(B,1,T,H,W) -> (B,64,ceil(T/4),H/8,W/8): batched WanVACEPipeline.prepare_masks (8x8 pixel-unshuffle + nearest in time)."""
    B, _, T, H, W = mask.shape
    h, w = H // (s * patch) * patch, W // (s * patch) * patch
    m = mask[:, 0].reshape(B, T, h, s, w, s).permute(0, 3, 5, 1, 2, 4).flatten(1, 2)
    return F.interpolate(m, size=((T + t - 1) // t, h, w), mode="nearest-exact")


def drop_source(ctrl, drop):
    """Zero the inactive (kept-source) latent channels 0-15 where drop (B,) is True; reactive + mask channels stay."""
    keep = (~drop).to(ctrl.dtype).view(-1, 1, 1, 1, 1)
    return torch.cat([ctrl[:, :16] * keep, ctrl[:, 16:]], 1)


class TextBank:
    """Precomputed umT5 embeddings (trimmed) for the templated change texts; row -1 is the empty prompt."""

    def __init__(self, path, device):
        from safetensors.torch import load_file
        d = load_file(path)
        self.emb, self.lens, self.dev = d["emb"], d["lens"], device

    def get(self, text_idx, use):
        out = torch.zeros(len(text_idx), MAX_TXT, self.emb.shape[-1], dtype=torch.bfloat16)
        for k, (i, u) in enumerate(zip(text_idx, use)):
            j = int(i) if bool(u) else self.emb.shape[0] - 1
            L = int(self.lens[j])
            out[k, :L] = self.emb[j, :L]
        return out.to(self.dev)


class WanEditor:
    def __init__(self, device="cuda", lora_rank=0, ckpt=None):
        from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
        self.dev = device
        self.vae = AutoencoderKLWan.from_pretrained(WAN_REPO, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
        self.vae.requires_grad_(False)
        self.tr = WanVACETransformer3DModel.from_pretrained(WAN_REPO, subfolder="transformer", torch_dtype=torch.bfloat16).to(device)
        self.tr.requires_grad_(False)
        if lora_rank:
            from peft import LoraConfig
            self.tr.add_adapter(LoraConfig(r=lora_rank, lora_alpha=lora_rank, init_lora_weights="gaussian",
                                           target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
            for n, p in self.tr.named_parameters():
                if "lora_" in n:
                    p.data = p.data.float()
        if ckpt:
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            own = dict(self.tr.named_parameters())
            with torch.no_grad():
                for k, v in sd["model"].items():
                    own[k].copy_(v.to(own[k].dtype))
        c = self.vae.config
        self.mean = torch.tensor(c.latents_mean, device=device).view(1, c.z_dim, 1, 1, 1)
        self.std = torch.tensor(c.latents_std, device=device).view(1, c.z_dim, 1, 1, 1)
        self.n_vace = len(self.tr.config.vace_layers)

    def trainable_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.tr.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def encode(self, video, chunk=4):
        dt = self.vae.dtype
        out = [self.vae.encode(video[i:i + chunk].to(self.dev, dt)).latent_dist.mode() for i in range(0, video.shape[0], chunk)]
        return (torch.cat(out).float() - self.mean) / self.std

    @torch.no_grad()
    def control(self, video, mask):
        """Batched equivalent of WanVACEPipeline.prepare_video_latents + prepare_masks (no reference images)."""
        video, mask = video.to(self.dev), (mask.to(self.dev) > 0.5).float()
        B = video.shape[0]
        cap = 8 if self.vae.dtype == torch.bfloat16 else 4        # fp32 eval VAE + resident metric models: 16 clips OOM
        both = self.encode(torch.cat([video * (1 - mask), video * mask]), chunk=min(2 * B, cap))
        lat = torch.cat([both[:B], both[B:]], 1)
        return torch.cat([lat, unshuffle_mask(mask, self.tr.config.patch_size[1])], 1)

    def velocity(self, x, t, text, ctrl, scale=1.0):
        sc = torch.full((self.n_vace,), float(scale), device=self.dev, dtype=torch.bfloat16)
        return self.tr(hidden_states=x.to(torch.bfloat16), timestep=t * 1000.0, encoder_hidden_states=text,
                       control_hidden_states=ctrl.to(torch.bfloat16), control_hidden_states_scale=sc, return_dict=False)[0]

    @torch.no_grad()
    def sample(self, ctrl, text, null_text, noise, n_steps=25, cfg=5.0, ctrl_scale=1.0, flow_shift=3.0, src_cfg=None,
               ctrl_neg=None, move_cfg=0.0, on_step=None, twig_w=0.0):
        """UniPC flow sampler (Wan's default), batched. cfg applies to text (VACE context is in both branches).
        src_cfg: dual guidance as in the Sana editor, u0 + src_cfg*(u - u0) + cfg*(v - u), where u0 has the kept-source
        channels zeroed (requires training with p_drop_src).
        move_cfg/ctrl_neg: motion guidance, + move_cfg * (v(text, ctrl) - v(text, ctrl_neg)) with ctrl_neg a stay_context.
        on_step(i, tt, x, vc) -> new ctrl or None: R5 twig loop; the returned context replaces ctrl from the next step on.
        twig_w: loop guidance once the twig has fired, + twig_w * (v(text, ctrl_twig) - v(text, ctrl_original))."""
        from diffusers import UniPCMultistepScheduler
        sch = UniPCMultistepScheduler.from_pretrained(WAN_REPO, subfolder="scheduler", flow_shift=flow_shift)
        sch.set_timesteps(n_steps, device=self.dev)
        x = noise.to(self.dev).float()
        ctrl0 = drop_source(ctrl, torch.ones(ctrl.shape[0], dtype=torch.bool, device=ctrl.device)) if src_cfg is not None else None
        ctrl_orig = ctrl
        for i, t in enumerate(sch.timesteps):
            tt = (t / 1000.0).expand(x.shape[0]).to(self.dev)
            v = self.velocity(x, tt, text, ctrl, ctrl_scale).float()
            vc = v
            if src_cfg is not None:
                u = self.velocity(x, tt, null_text, ctrl, ctrl_scale).float() if cfg != 1.0 else v
                u0 = self.velocity(x, tt, null_text, ctrl0, ctrl_scale).float()
                v = u0 + src_cfg * (u - u0) + cfg * (v - u)
            elif cfg != 1.0:
                u = self.velocity(x, tt, null_text, ctrl, ctrl_scale).float()
                v = u + cfg * (v - u)
            if ctrl_neg is not None and move_cfg:
                v = v + move_cfg * (vc - self.velocity(x, tt, text, ctrl_neg, ctrl_scale).float())
            if twig_w and ctrl is not ctrl_orig:
                v = v + twig_w * (vc - self.velocity(x, tt, text, ctrl_orig, ctrl_scale).float())
            if on_step is not None:
                new = on_step(i, tt, x, vc)
                if new is not None:
                    ctrl = new
                    if src_cfg is not None:
                        ctrl0 = drop_source(ctrl, torch.ones(ctrl.shape[0], dtype=torch.bool, device=ctrl.device))
            x = sch.step(v, t, x, return_dict=False)[0]
        return x

    @torch.no_grad()
    def decode_last(self, lat, chunk=2):
        z = lat.float() * self.std + self.mean
        outs = []
        for i in range(0, z.shape[0], chunk):
            v = self.vae.decode(z[i:i + chunk].to(self.vae.dtype)).sample.float()                         # (b,3,5,H,W) in [-1,1]
            outs.append(((v[:, :, -1].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu())
        return torch.cat(outs)


def paste_back(img_u8, src_u8, R):
    """Feathered source paste-back outside R (the Sana editors' 'latent+pixel' protocol)."""
    soft = F.avg_pool2d(F.max_pool2d(R.float(), 33, 1, 16), 33, 1, 16).cpu()
    return (soft * img_u8.float() + (1 - soft) * src_u8.float()).round().clamp(0, 255).to(torch.uint8)
