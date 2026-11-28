"""R4 Wan editor pieces that do not need the 1.3B weights."""
import types
import numpy as np
import torch


def test_unshuffle_matches_pipeline():
    from diffusers.pipelines.wan.pipeline_wan_vace import WanVACEPipeline
    from twigs.wan.model import unshuffle_mask
    stub = types.SimpleNamespace(vae_scale_factor_temporal=4, vae_scale_factor_spatial=8, transformer_2=None,
                                 transformer=types.SimpleNamespace(config=types.SimpleNamespace(patch_size=(1, 2, 2))))
    g = torch.Generator().manual_seed(0)
    m = (torch.rand(1, 3, 5, 64, 96, generator=g) > 0.5).float()          # pipeline masks are 3-channel videos
    ref = WanVACEPipeline.prepare_masks(stub, m, [[]])   # no-reference path of __call__ (empty list per video)
    ours = unshuffle_mask(m[:, :1])
    assert ours.shape == ref.shape == (1, 64, 2, 8, 12)
    assert torch.equal(ours, ref)


def _batch(B=4):
    src = torch.randint(0, 255, (B, 3, 512, 512), dtype=torch.uint8)
    sm = torch.zeros(B, 512, 512, dtype=torch.bool)
    sm[:, 100:200, 100:180] = True
    tm = torch.zeros(B, 512, 512, dtype=torch.bool)
    tm[:, 120:220, 300:380] = True
    t128 = torch.zeros(B, 128, 128, dtype=torch.uint8)
    t128[:, 30:55, 75:95] = 255
    kp = torch.zeros(B, 17, 3)
    kp[:, :, 0] = torch.linspace(300, 380, 17)
    kp[:, :, 1] = torch.linspace(120, 220, 17)
    kp[:, :, 2] = 1.0
    b = dict(src_box=torch.tensor([[100.0, 100, 180, 200]] * B), tgt_box=torch.tensor([[300.0, 120, 380, 220]] * B),
             tgt_mask128=t128, kp=kp, has_pose=torch.ones(B, dtype=torch.bool))
    return src, sm, tm, b


def test_build_context_semantics():
    from twigs.wan.model import build_context, target_clip, N_FRAMES
    src, sm, tm, b = _batch()
    pres = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.bool)
    video, mask, R = build_context(src, sm, tm, b, pres)
    assert video.shape == (4, 3, N_FRAMES, 512, 512) and mask.shape == (4, 1, N_FRAMES, 512, 512)
    srcf = src.float() / 127.5 - 1
    assert torch.allclose(video[:, :, 0], srcf) and mask[:, :, 0].sum() == 0          # frame 0 = source, kept
    assert torch.equal(mask[:, 0, 1].bool(), R[:, 0]) and torch.equal(mask[:, 0, 4].bool(), R[:, 0])
    out = ~R[:, 0]
    assert torch.allclose(video[:, :, 1].permute(1, 0, 2, 3)[:, out], srcf.permute(1, 0, 2, 3)[:, out])  # outside R = source
    # mask/box/pose subsets include the target location in R; text-only does not reach it
    assert R[0, 0, 170, 340] and R[1, 0, 170, 340] and R[2, 0, 170, 340] and not R[3, 0, 170, 340]
    # mask subset: warped object shown inside the target mask (not grey); text-only: grey inside R
    assert video[0, :, 1, 170, 340].abs().sum() > 0
    assert video[3, :, 1, 150, 140].abs().sum() == 0
    clip = target_clip(src, src)
    assert clip.shape == video.shape


def test_drop_source():
    from twigs.wan.model import drop_source
    c = torch.randn(3, 96, 2, 4, 4)
    d = drop_source(c, torch.tensor([True, False, True]))
    assert torch.equal(d[1], c[1]) and torch.all(d[0, :16] == 0) and torch.equal(d[0, 16:], c[0, 16:])


def test_stay_context():
    from twigs.wan.model import stay_context
    B, H = 2, 16
    src = torch.randint(0, 256, (B, 3, H, H), dtype=torch.uint8)
    src_m = torch.zeros(B, H, H, dtype=torch.bool); src_m[:, 2:6, 2:6] = True
    R = torch.zeros(B, 1, H, H, dtype=torch.bool); R[:, :, 0:10, 0:10] = True
    video = torch.full((B, 3, 5, H, H), 0.5)
    video[:, :, 0] = src.float() / 127.5 - 1
    neg = stay_context(video, src, src_m, R)
    srcf = src.float() / 127.5 - 1
    assert neg.shape == video.shape
    assert torch.equal(neg[:, :, 0], video[:, :, 0])                          # frame 0 untouched
    for f in range(1, 5):
        assert torch.equal(neg[:, :, f][:, :, 2:6, 2:6], srcf[:, :, 2:6, 2:6])  # object stays where it was
        assert (neg[:, :, f][:, :, 8, 8] == 0).all()                         # rest of R is grey
        assert torch.equal(neg[:, :, f][:, :, 12:, 12:], srcf[:, :, 12:, 12:])  # outside R = source


def test_loss_weights():
    from twigs.wan.train import loss_weights, weighted_mse
    R = torch.zeros(2, 1, 512, 512, dtype=torch.bool); R[:, :, :64, :64] = True      # 8x8 latent cells
    err = torch.rand(2, 16, 2, 64, 64)
    assert torch.allclose(weighted_mse(err, loss_weights(R)), err.mean())           # default = W1's plain mean
    w = loss_weights(R, 4.0, False)
    assert w.shape == (2, 1, 2, 64, 64)
    assert (w[:, :, 0] == 0).all()                                                  # source frame dropped
    assert (w[:, :, 1, :8, :8] == 5).all() and (w[:, :, 1, 8:, 8:] == 1).all()      # region up-weighted x(1+4)
    e = torch.zeros_like(err); e[:, :, 1, :8, :8] = 1.0
    assert abs(weighted_mse(e, w).item() - 5 * 64 / (5 * 64 + (4096 - 64))) < 1e-6


def test_silhouette_twig_pieces():
    from twigs.wan.twig import MaskTwig, twig_inputs, box_raster, feedback_conditions, target64, mask_loss, IN_CH
    B = 2
    x0h = torch.randn(B, 16, 2, 64, 64)
    R = torch.zeros(B, 1, 512, 512, dtype=torch.bool); R[:, :, 100:400, 100:400] = True
    src = torch.zeros(B, 512, 512, dtype=torch.bool); src[:, 150:250, 150:250] = True
    kp = torch.zeros(B, 17, 3); kp[0, :4] = torch.tensor([[200., 200., 1.], [300., 220., 1.], [250., 350., 1.], [260., 300., 1.]])
    b = dict(tgt_box=torch.tensor([[0., 0., 512., 512.]] * B), tgt_mask128=torch.zeros(B, 128, 128, dtype=torch.uint8), kp=kp)
    pres = torch.tensor([[False, True, True, True], [False, True, False, True]])     # box bit set: must be ignored (R5)
    hint = box_raster(b, pres)
    assert hint[0].any() and not hint[1].any()                       # pose extent only; the box is never used
    assert hint[0, 0, 200:350, 200:300].all() and not hint[0, 0, 0, 0]
    x = twig_inputs(x0h, R, src, hint, torch.tensor([0.9, 0.3]))
    assert x.shape == (B, IN_CH, 64, 64)
    head = MaskTwig(ch=16)
    logit = head(x)
    assert logit.shape == (B, 1, 64, 64)
    tgt = target64(src)
    loss = mask_loss(logit, tgt)
    loss.backward()
    assert all(p.grad is not None for p in head.parameters())
    pred = torch.zeros(B, 1, 64, 64); pred[0, :, 10:20, 10:20] = 1; pred[0, :, 30:40, 30:40] = 1   # second blob inside R
    m, b2, p2, use = feedback_conditions(pred, R, b, pres)
    assert use.tolist() == [True, False]                             # empty prediction is not fed back
    assert not m[0, 80:100, 80:160].any() and m[0, 100:160, 100:160].all() and m[0, 240:320, 240:320].all()   # clipped to R
    assert p2[0, 0] and not p2[1, 0]
    assert b2["tgt_mask128"][0].max() == 255 and b2["tgt_mask128"][1].max() == 0


def test_skeleton_twig_hint():
    from twigs.wan.twig import MaskTwig, twig_inputs, twig_hint, IN_CH
    B = 2
    kp = torch.zeros(B, 17, 3)
    kp[0, 5] = torch.tensor([200., 200., 1.]); kp[0, 7] = torch.tensor([200., 320., 1.])   # left shoulder -> elbow limb
    b = dict(tgt_box=torch.zeros(B, 4), kp=kp, has_pose=torch.tensor([True, True]), tgt_mask128=torch.zeros(B, 128, 128, dtype=torch.uint8))
    pres = torch.tensor([[False, False, True, False], [False, False, False, True]])
    h = twig_hint(b, pres, skel=True)
    assert h.shape == (B, 2, 512, 512)
    assert h[0, 1, 250, 198:203].any() and not h[0, 1, 50, 50]      # limb drawn, background empty
    assert not h[1].any()                                            # no pose supplied -> no hint
    x = twig_inputs(torch.randn(B, 16, 2, 64, 64), torch.ones(B, 1, 512, 512, dtype=torch.bool),
                    torch.zeros(B, 512, 512, dtype=torch.bool), h, torch.tensor([0.95, 0.9]))
    assert x.shape == (B, IN_CH + 1, 64, 64)
    assert MaskTwig(ch=16, in_ch=IN_CH + 1)(x).shape == (B, 1, 64, 64)


def test_text_film_twig():
    from twigs.wan.twig import MaskTwig, pool_text, IN_CH
    B = 2
    txt = torch.zeros(B, 8, 32); txt[0, :3] = 1.0; txt[1, :5] = -2.0
    p = pool_text(txt)
    assert torch.allclose(p[0], torch.ones(32)) and torch.allclose(p[1], -2 * torch.ones(32))
    head = MaskTwig(ch=16, in_ch=IN_CH + 1, txt_dim=32)
    x = torch.randn(B, IN_CH + 1, 64, 64)
    base = MaskTwig(ch=16, in_ch=IN_CH + 1)
    base.load_state_dict({k: v for k, v in head.state_dict().items() if not k.startswith("film")})
    assert torch.allclose(head(x, p), base(x), atol=1e-5)        # zero-init FiLM = identity at the start
    head(x, p).mean().backward()
    assert head.film[-1].weight.grad is not None
