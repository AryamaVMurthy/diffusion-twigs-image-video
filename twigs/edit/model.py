"""Frame-editing model (plan R3.3): frozen Sana + LoRA + source-latent channel concat + change conditions (+ optional twig)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from twigs.constants import ENC_CH, INJECT_BLOCKS
from twigs.model.modules import SmallEnc, FixedEnc, TwigHead

CHANGE_MODS = ("mask", "box", "pose", "text")     # bit order of edit subsets
LOWRES = {"mask": 1, "box": 1, "pose": 17}        # 64x64 low-res channels per spatial change modality


def widen_patch_embed(tr, extra=32):
    """Patch-embed conv 32 -> 32+extra input channels; extra weights zero-init (model starts as exact Sana)."""
    old = tr.patch_embed.proj
    new = nn.Conv2d(old.in_channels + extra, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :old.in_channels] = old.weight
        if old.bias is not None:
            new.bias.copy_(old.bias)
    tr.patch_embed.proj = new.to(old.weight.device, old.weight.dtype)
    tr.config.in_channels = old.in_channels + extra
    return tr


class EditModel(nn.Module):
    def __init__(self, transformer, twig=False, feedback_after=0.6, inject_blocks=INJECT_BLOCKS, t_min=0.05, src_mode="channel"):
        super().__init__()
        self.tr = transformer
        # "channel": source latent concatenated on channels (same positions); "token": source tokens placed beside the
        # noisy tokens (latent laid out 16x32) so global attention can fetch appearance from where the object WAS.
        self.src_mode = src_mode
        cfg = transformer.config
        d = cfg.num_attention_heads * cfg.attention_head_dim
        self.d, self.grid, self.inject_blocks = d, cfg.sample_size, tuple(inject_blocks)
        self.twig, self.feedback_after, self.t_min = twig, feedback_after, t_min
        self.src_mask_enc = FixedEnc(1, ENC_CH)                         # which object (always given)
        self.low_enc = nn.ModuleDict({m: FixedEnc(c + 1, ENC_CH) for m, c in LOWRES.items()})
        self.hint_proj = nn.ModuleDict({m: nn.Conv2d(32, ENC_CH, 1) for m in ("mask", "box", "pose")})
        if twig:   # twig = the target object mask (the model's own motion plan), x0-param
            self.evol_enc = SmallEnc(1, ENC_CH)
            self.head = TwigHead(1, d, ENC_CH)
        self.to_hidden = nn.Sequential(nn.Conv2d(ENC_CH, d, 1), nn.SiLU())
        self.inject = nn.ModuleList(nn.Linear(d, d) for _ in self.inject_blocks)
        for lin in self.inject:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self._res0 = self._h = None
        transformer.patch_embed.register_forward_hook(lambda m, a, o: o if self._res0 is None else o + self._pad(self._res0).to(o.dtype))
        transformer.proj_out.register_forward_pre_hook(lambda m, a: setattr(self, "_h", a[0]))

    def _pad(self, r):
        """(B,256,d) residual on the noisy tokens -> (B,512,d) with zeros on the source tokens (token mode)."""
        if self.src_mode not in ("token", "both") or not torch.is_tensor(r):
            return r
        B, N, d = r.shape
        g = self.grid
        r = r.view(B, g, g, d)
        return torch.cat([r, torch.zeros_like(r)], 2).view(B, 2 * N, d)

    def new_modules(self):
        mods = [self.src_mask_enc, self.low_enc, self.hint_proj, self.to_hidden, self.inject]
        if self.src_mode in ("channel", "both"):
            mods.append(self.tr.patch_embed.proj)
        if self.twig:
            mods += [self.evol_enc, self.head]
        return mods

    def trainable_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd):
        own = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                own[k].copy_(v.to(own[k].dtype))

    def forward(self, z, src, t, text_emb, text_mask, cond, z_twig=None, inject_evolving=True):
        """cond: {'src_mask': (B,1,64,64), m: (value (B,C,64,64), vis (B,1,64,64), present (B,)), '_hint': {m: (B,32,16,16)}}"""
        B = z.shape[0]
        feat = self.src_mask_enc(cond["src_mask"])
        for m in LOWRES:
            v, vis, present = cond[m]
            feat = feat + self.low_enc[m](torch.cat([v * vis, vis], 1)) * present.view(B, 1, 1, 1).to(v.dtype)
        for m, h in cond["_hint"].items():
            feat = feat + self.hint_proj[m](h.to(self.hint_proj[m].weight.dtype))
        evo = None
        if self.twig:
            evo = self.evol_enc(z_twig)
            # late feedback: only inject the twig once it is informative (t below feedback_after)
            gate = (t < self.feedback_after).to(evo.dtype).view(B, 1, 1, 1) if inject_evolving else 0.0
            feat = feat + evo * gate
        tok = self.to_hidden(feat).flatten(2).transpose(1, 2)
        res = [lin(tok) for lin in self.inject]
        samples = [0] * max(self.inject_blocks[1:])
        for r, blk in zip(res[1:], self.inject_blocks[1:]):
            samples[blk - 2] = self._pad(r)
        self._res0 = res[0]
        dt = self.tr.patch_embed.proj.weight.dtype
        if self.src_mode == "channel":
            x = torch.cat([z, src], 1)
        elif self.src_mode == "token":
            x = torch.cat([z, src], 3)                                  # (B,32,16,32): noisy | source tokens
        else:   # "both": per-position source channels AND a separate source-token half for moved content
            x = torch.cat([torch.cat([z, src], 1), torch.cat([src, src], 1)], 3)
        try:
            v = self.tr(hidden_states=x.to(dt), encoder_hidden_states=text_emb.to(dt),
                        encoder_attention_mask=text_mask, timestep=t * 1000.0, controlnet_block_samples=samples,
                        return_dict=False)[0]
        finally:
            self._res0 = None
        if self.src_mode in ("token", "both"):
            v = v[..., :self.grid]                                   # velocity of the noisy half only
        v_tw = None
        if self.twig:
            h = self._h.transpose(1, 2)
            if self.src_mode in ("token", "both"):
                h = h.reshape(B, self.d, self.grid, 2 * self.grid)[..., :self.grid]
            h = h.reshape(B, self.d, self.grid, self.grid)
            x0 = self.head(h, evo)
            v_tw = (z_twig.float() - x0.float()) / t.float().clamp_min(self.t_min).view(B, 1, 1, 1)
        return v, v_tw


def build_edit_model(twig=False, device="cuda", lora_rank=32, feedback_after=0.6, src_mode="channel"):
    from twigs.model.sana import load_transformer, add_lora
    tr = add_lora(load_transformer(device=device), rank=lora_rank)
    if src_mode in ("channel", "both"):
        widen_patch_embed(tr)
        tr.patch_embed.proj.weight.data = tr.patch_embed.proj.weight.data.float()
        if tr.patch_embed.proj.bias is not None:
            tr.patch_embed.proj.bias.data = tr.patch_embed.proj.bias.data.float()
        tr.patch_embed.proj.requires_grad_(True)
    m = EditModel(tr, twig=twig, feedback_after=feedback_after, src_mode=src_mode)
    for mod in m.new_modules():
        mod.to(device=device, dtype=torch.float32)
    return m


def gauss_heatmaps(kp, has_pose, res=64, img=512, sigma=1.5):
    """(B,17,3) keypoints -> (B,17,res,res) gaussian heatmaps (zero for non-persons / low-confidence joints)."""
    B = kp.shape[0]
    g = torch.arange(res, device=kp.device).float() + 0.5
    x = kp[..., 0] * res / img
    y = kp[..., 1] * res / img
    ok = ((kp[..., 2] > 0.3) & has_pose[:, None]).float()
    hm = torch.exp(-((g[None, None, None, :] - x[..., None, None]) ** 2 + (g[None, None, :, None] - y[..., None, None]) ** 2)
                   / (2 * sigma ** 2))
    return hm * ok[..., None, None]
