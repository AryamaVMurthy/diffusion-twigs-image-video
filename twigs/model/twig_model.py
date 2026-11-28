"""TwigModel: frozen Sana trunk + LoRA + condition adapters + evolving twig states (plan §4)."""
import torch
import torch.nn as nn

from twigs.constants import TWIGS, CH, INJECT_BLOCKS, ENC_CH, N_SEG, N_BOX
from twigs.model.modules import SmallEnc, FixedEnc, TwigHead, ClassEnc


class TwigModel(nn.Module):
    """variant: 'A' (fixed adapters only) | 'B' (+ twig heads) | 'C' (+ evolving-state injection)."""

    def __init__(self, transformer, variant: str, twigs=TWIGS, inject_blocks=INJECT_BLOCKS, twig_param="x0", t_min=0.05, twig_stopgrad=False,
                 hints=False, class_emb=False, cnet_blocks=0):
        super().__init__()
        assert variant in ("A", "B", "C") and inject_blocks[0] == 0 and twig_param in ("x0", "v")
        self.tr, self.variant = transformer, variant
        # Twig heads predict the clean state x0 and the velocity follows analytically (x-prediction with v-loss):
        # a 64-ch encoding of the noisy state cannot carry 133/80 independent noise channels needed for direct v.
        self.twig_param, self.t_min = twig_param, t_min
        # stop-gradient: twig losses train only heads/encoders, never the shared trunk (LoRA) or injection path
        self.twig_stopgrad = twig_stopgrad
        self.use_hints, self.use_class_emb = hints, class_emb
        self.cnet_blocks = cnet_blocks
        self.twigs = tuple(twigs) if variant in ("B", "C") else ()
        cfg = transformer.config
        d = cfg.num_attention_heads * cfg.attention_head_dim
        self.d, self.inject_blocks = d, tuple(inject_blocks)
        self.grid = cfg.sample_size
        self.fixed_enc = nn.ModuleDict({m: FixedEnc(CH[m] + 1, ENC_CH) for m in TWIGS
                                        if not (class_emb and m in ("seg", "box"))})
        if hints:   # H1: DC-AE latents of 512 px renders, one projection per modality
            self.hint_proj = nn.ModuleDict({m: nn.Conv2d(32, ENC_CH, 1) for m in ("seg", "depth", "box")})
        if class_emb:   # H2: learned per-pixel class embeddings (+ void and unknown ids)
            self.cls_enc = nn.ModuleDict({"seg": ClassEnc(N_SEG + 2), "box": ClassEnc(N_BOX + 2)})
        self.evol_enc = nn.ModuleDict({m: SmallEnc(CH[m], ENC_CH) for m in self.twigs})
        self.heads = nn.ModuleDict({m: TwigHead(CH[m], d, ENC_CH) for m in self.twigs})
        self.to_hidden = nn.Sequential(nn.Conv2d(ENC_CH, d, 1), nn.SiLU())
        if cnet_blocks:   # H3: trainable copy of the first K trunk blocks reading the condition features
            import copy
            self.cnet = nn.ModuleList(copy.deepcopy(transformer.transformer_blocks[i]) for i in range(cnet_blocks))
            for blk in self.cnet:
                for n_, p_ in blk.named_parameters():
                    p_.requires_grad_("lora_" not in n_)
                    if "lora_" in n_:
                        p_.data.zero_()
            self.cnet_in = nn.Linear(d, d)
            self.cnet_out = nn.ModuleList(nn.Linear(d, d) for _ in range(cnet_blocks))
            for lin in list(self.cnet_out):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        self.inject = nn.ModuleList(nn.Linear(d, d) for _ in self.inject_blocks)
        for lin in self.inject:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self._res0, self._h = None, None
        self.record = False
        self.stats = {}
        self._hooks = [transformer.patch_embed.register_forward_hook(self._add_res0),
                       transformer.proj_out.register_forward_pre_hook(self._grab_h)]
        for b in self.inject_blocks:
            self._hooks.append(transformer.transformer_blocks[b].register_forward_pre_hook(self._mk_rec(b)))

    # ---- hooks -------------------------------------------------------------------------------
    def _add_res0(self, mod, args, out):
        return out if self._res0 is None else out + self._res0.to(out.dtype)

    def _grab_h(self, mod, args):
        self._h = args[0]

    def _mk_rec(self, b):
        def rec(mod, args):
            if self.record:
                self.stats[f"hnorm{b}"] = args[0].detach().float().norm(dim=-1).mean().item()
        return rec

    # ---- params ------------------------------------------------------------------------------
    def new_modules(self):
        mods = [self.fixed_enc, self.evol_enc, self.heads, self.to_hidden, self.inject]
        if self.cnet_blocks:
            mods += [self.cnet, self.cnet_in, self.cnet_out]
        if self.use_hints:
            mods.append(self.hint_proj)
        if self.use_class_emb:
            mods.append(self.cls_enc)
        return mods

    def trainable_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd):
        own = dict(self.named_parameters())
        missing = [k for k, v in own.items() if v.requires_grad and k not in sd]
        assert not missing, f"missing trainable params: {missing[:5]}"
        with torch.no_grad():
            for k, v in sd.items():
                own[k].copy_(v.to(own[k].dtype))

    # ---- forward -----------------------------------------------------------------------------
    def _cnet(self, z_rgb, t, text_emb, text_mask, tok):
        """ControlNet-style branch: replicate the trunk's input path, add condition tokens, run K copied blocks."""
        tr, B = self.tr, z_rgb.shape[0]
        dt = tr.patch_embed.proj.weight.dtype
        h = tr.patch_embed(z_rgb.to(dt))
        temb, _ = tr.time_embed(t * 1000.0, batch_size=B, hidden_dtype=h.dtype)
        enc = tr.caption_norm(tr.caption_projection(text_emb.to(dt)).view(B, -1, h.shape[-1]))
        bias = ((1 - text_mask.to(h.dtype)) * -10000.0).unsqueeze(1)
        h = h + self.cnet_in(tok).to(h.dtype)
        outs = []
        for blk, lin in zip(self.cnet, self.cnet_out):
            h = blk(h, None, enc, bias, temb, self.grid, self.grid)
            outs.append(lin(h))
        return outs

    def forward(self, z_rgb, z_twig, t, text_emb, text_mask, cond, z_inject=None, inject_evolving=True):
        B = z_rgb.shape[0]
        feat = 0
        for m in TWIGS:
            v, vis, present = cond[m]
            if self.use_class_emb and m in ("seg", "box"):
                f = self.cls_enc[m](cond["_cls"][m])     # absent/masked cells carry the "unknown" id
            else:
                f = self.fixed_enc[m](torch.cat([v * vis, vis], dim=1))
            feat = feat + f * present.view(B, 1, 1, 1).to(f.dtype)
        if self.use_hints and "_hint" in cond:
            for m, h in cond["_hint"].items():
                feat = feat + self.hint_proj[m](h.to(self.hint_proj[m].weight.dtype))
        evo_head = {m: self.evol_enc[m](z_twig[m]) for m in self.twigs}
        if self.variant == "C" and inject_evolving:
            evo_inj = evo_head if z_inject is None else {m: self.evol_enc[m](z_inject[m]) for m in self.twigs}
            for m in self.twigs:
                feat = feat + evo_inj[m]
        tok = self.to_hidden(feat).flatten(2).transpose(1, 2)
        res = [lin(tok) for lin in self.inject]
        if self.record:
            for b, r in zip(self.inject_blocks, res):
                self.stats[f"rnorm{b}"] = r.detach().float().norm(dim=-1).mean().item()
        samples = [0] * max(self.inject_blocks[1:]) if len(self.inject_blocks) > 1 else None
        for r, blk in zip(res[1:], self.inject_blocks[1:]):
            samples[blk - 2] = r
        if self.cnet_blocks:
            for i, c in enumerate(self._cnet(z_rgb, t, text_emb, text_mask, tok)):
                samples[i] = samples[i] + c            # added after trunk block i+1
        self._res0 = res[0]
        dt = self.tr.patch_embed.proj.weight.dtype   # match the pipeline: inputs in the trunk dtype (keeps the attention-mask bias dtype consistent)
        try:
            v_rgb = self.tr(hidden_states=z_rgb.to(dt), encoder_hidden_states=text_emb.to(dt),
                            encoder_attention_mask=text_mask, timestep=t * 1000.0,
                            controlnet_block_samples=samples, return_dict=False)[0]
        finally:
            self._res0 = None
        h = self._h.transpose(1, 2).reshape(B, self.d, self.grid, self.grid)
        if self.twig_stopgrad:
            h = h.detach()
        out = {m: self.heads[m](h, evo_head[m]) for m in self.twigs}
        if self.twig_param == "x0":
            tt = t.float().clamp_min(self.t_min).view(B, 1, 1, 1)
            out = {m: (z_twig[m].float() - x.float()) / tt for m, x in out.items()}
        return v_rgb, out
