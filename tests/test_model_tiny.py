"""TwigModel logic on a tiny random Sana (CPU)."""
import pytest
import torch

from twigs.constants import TWIGS, CH
from twigs.model.twig_model import TwigModel
from twigs.train.loss import corrupt, sample_t, masked_mse
from twigs.sample.solvers import time_grid, EulerSolver, DPMSolver2M

diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")


def tiny_sana():
    from diffusers import SanaTransformer2DModel
    torch.manual_seed(0)
    return SanaTransformer2DModel(
        in_channels=32, out_channels=32, num_attention_heads=2, attention_head_dim=8, num_layers=20,
        num_cross_attention_heads=2, cross_attention_head_dim=8, cross_attention_dim=16,
        caption_channels=32, mlp_ratio=2.5, sample_size=16, patch_size=1).eval()


def tiny_model(variant, lora=True):  # noqa
    from twigs.model.sana import add_lora
    tr = tiny_sana()
    if lora:
        tr = add_lora(tr)
    return TwigModel(tr, variant).eval()


def inputs(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, 32, 16, 16, generator=g)
    tw = {m: torch.randn(B, CH[m], 16, 16, generator=g) for m in TWIGS}
    t = torch.rand(B, generator=g)
    emb = torch.randn(B, 7, 32, generator=g)
    mask = torch.ones(B, 7, dtype=torch.long)
    mask[0, 5:] = 0
    cond = {m: (torch.rand(B, CH[m], 64, 64, generator=g), torch.ones(B, 1, 64, 64), torch.ones(B)) for m in TWIGS}
    return z, tw, t, emb, mask, cond


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_zero_init_equivalence(variant):
    m = tiny_model(variant)
    z, tw, t, emb, mask, cond = inputs()
    with torch.no_grad():
        ref = m.tr(hidden_states=z, encoder_hidden_states=emb, encoder_attention_mask=mask, timestep=t * 1000,
                   return_dict=False)[0]
        out, vt = m(z, tw, t, emb, mask, cond)
    assert torch.equal(ref, out)
    assert set(vt) == (set() if variant == "A" else set(TWIGS))


def test_injection_points():
    m = tiny_model("C")
    seen = {}
    for b in range(20):
        m.tr.transformer_blocks[b].register_forward_pre_hook(lambda mod, a, b=b: seen.__setitem__(b, a[0].clone()))
    z, tw, t, emb, mask, cond = inputs()
    with torch.no_grad():
        m(z, tw, t, emb, mask, cond)
        base = dict(seen)
        torch.nn.init.normal_(m.inject[1].bias)   # block 9 residual = constant bias vector
        m(z, tw, t, emb, mask, cond)
    for b in range(9):
        assert torch.equal(seen[b], base[b]), b
    d = seen[9] - base[9]
    assert torch.allclose(d, m.inject[1].bias.expand_as(d), atol=1e-6)
    with torch.no_grad():
        m.inject[1].bias.zero_()
        torch.nn.init.normal_(m.inject[0].bias)
        m(z, tw, t, emb, mask, cond)
    d0 = seen[0] - base[0]
    assert torch.allclose(d0, m.inject[0].bias.expand_as(d0), atol=1e-6)
    with torch.no_grad():
        m.inject[0].bias.zero_()
        torch.nn.init.normal_(m.inject[2].bias)
        m(z, tw, t, emb, mask, cond)
    for b in range(18):
        assert torch.allclose(seen[b], base[b], atol=1e-6), b
    assert not torch.allclose(seen[18], base[18])


def _nonzero_inject(m):
    with torch.no_grad():
        for lin in m.inject:
            torch.nn.init.normal_(lin.weight, std=0.05)


def test_absent_modality_is_zero():
    m = tiny_model("C")
    _nonzero_inject(m)
    z, tw, t, emb, mask, cond = inputs()
    v, vis, p = cond["seg"]
    cond["seg"] = (v, vis, torch.zeros(2))
    with torch.no_grad():
        a, _ = m(z, tw, t, emb, mask, cond)
        cond["seg"] = (torch.rand_like(v), vis, torch.zeros(2))
        b, _ = m(z, tw, t, emb, mask, cond)
    assert torch.equal(a, b)


def test_B_has_no_feedback_C_does():
    for variant, should_change in (("B", False), ("C", True)):
        m = tiny_model(variant)
        _nonzero_inject(m)
        z, tw, t, emb, mask, cond = inputs()
        tw2 = {k: v + 1.0 for k, v in tw.items()}
        with torch.no_grad():
            a, ta = m(z, tw, t, emb, mask, cond)
            b, tb = m(z, tw2, t, emb, mask, cond)
        assert (not torch.equal(a, b)) == should_change, variant
        assert not torch.equal(ta["seg"], tb["seg"])


def test_feedback_modes():
    m = tiny_model("C")
    _nonzero_inject(m)
    z, tw, t, emb, mask, cond = inputs()
    zeros = {k: torch.zeros_like(v) for k, v in tw.items()}
    with torch.no_grad():
        on, hon = m(z, tw, t, emb, mask, cond)
        off, hoff = m(z, tw, t, emb, mask, cond, inject_evolving=False)
        inj, hinj = m(z, tw, t, emb, mask, cond, z_inject=zeros)
        mb = tiny_model("B")
        mb.load_state_dict(m.state_dict(), strict=False)
        bo, hbo = mb(z, tw, t, emb, mask, cond)
    assert not torch.equal(on, off) and not torch.equal(on, inj)
    # C with feedback off == B with the same weights (RGB and twig heads)
    assert torch.allclose(off, bo, atol=1e-6)
    assert all(torch.allclose(hoff[k], hbo[k], atol=1e-6) for k in hoff)


def test_gradient_flow():
    m = tiny_model("C").train()
    z, tw, t, emb, mask, cond = inputs()
    out, vt = m(z, tw, t, emb, mask, cond)
    loss = out.pow(2).mean() + sum(v.pow(2).mean() for v in vt.values())
    loss.backward()
    for n, p in m.named_parameters():
        if p.requires_grad and n.startswith("inject"):
            assert p.grad is not None and p.grad.abs().sum() > 0, n
        if not p.requires_grad:
            assert p.grad is None, n
    lora_b = [p for n, p in m.named_parameters() if "lora_B" in n]
    assert lora_b and all(p.grad is not None for p in lora_b)


def test_flow_pieces():
    x0, eps = torch.randn(4, 3), torch.randn(4, 3)
    z, v = corrupt(x0, torch.zeros(4), eps)
    assert torch.equal(z, x0)
    z, v = corrupt(x0, torch.ones(4), eps)
    assert torch.equal(z, eps)
    t = torch.full((4,), 0.3)
    z, v = corrupt(x0, t, eps)
    assert torch.allclose(z - 0.3 * v, x0, atol=1e-6)
    ts = sample_t(20000, torch.Generator().manual_seed(0))
    assert 0 < ts.min() and ts.max() < 1 and abs(ts.median().item() - 0.75) < 0.02
    assert masked_mse(torch.ones(2, 3, 4, 4), torch.zeros(2, 3, 4, 4), torch.zeros(2, 1, 4, 4)) == 0


@pytest.mark.parametrize("solver", ["euler", "dpm2m"])
def test_solver_oracle(solver):
    from twigs.sample.solvers import make_solver
    g = torch.Generator().manual_seed(0)
    x0 = {"a": torch.randn(2, 3, generator=g), "b": torch.randn(2, 5, generator=g)}
    eps = {k: torch.randn_like(v) for k, v in x0.items()}
    for n in (1, 5, 20):
        S = make_solver(solver, n, "cpu", list(x0))
        z = {k: eps[k].clone() * S.ts[0] + (1 - S.ts[0]) * x0[k] for k in x0}
        for i in range(n):
            z = {k: S.step(i, k, eps[k] - x0[k], z[k]) for k in x0}
        for k in x0:
            assert torch.allclose(z[k], x0[k], atol=1e-4), (solver, n, k)


def test_time_grid():
    ts = time_grid(20)
    assert ts[0] == 1 and ts[-1] == 0 and (ts[1:] < ts[:-1]).all()
    S = DPMSolver2M(20, "cpu", ["x"])
    assert len(S.ts) == 21 and S.ts[-1] == 0 and torch.allclose(S.ts[:-1], ts[:-1], atol=5e-3)


def test_x0_param_exact_velocity():
    """With x0-param heads, a head that outputs the true x0 yields exactly v = eps - x0."""
    m = tiny_model("B")
    z, tw, t, emb, mask, cond = inputs()
    x0 = {k: torch.randn_like(v) for k, v in tw.items()}
    eps = {k: torch.randn_like(v) for k, v in tw.items()}
    t = torch.tensor([0.3, 0.8])
    zt = {k: (1 - t.view(-1, 1, 1, 1)) * x0[k] + t.view(-1, 1, 1, 1) * eps[k] for k in tw}
    for k, head in m.heads.items():
        head.forward = (lambda k: (lambda h, e: x0[k]))(k)
    with torch.no_grad():
        _, vt = m(z, zt, t, emb, mask, cond)
    for k in tw:
        assert torch.allclose(vt[k], eps[k] - x0[k], atol=1e-5)


def test_stopgrad_twig_loss_does_not_reach_trunk():
    from twigs.model.sana import add_lora
    m = TwigModel(add_lora(tiny_sana()), "C", twig_stopgrad=True).train()
    _nonzero_inject(m)
    z, tw, t, emb, mask, cond = inputs()
    _, vt = m(z, tw, t, emb, mask, cond)
    sum(v.pow(2).mean() for v in vt.values()).backward()
    lora = [p for n, p in m.named_parameters() if "lora_" in n]
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in lora)
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.inject.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads.parameters())


def test_cnet_zero_init_equivalence_and_grads():
    from twigs.model.sana import add_lora
    m = TwigModel(add_lora(tiny_sana()), "A", hints=True, class_emb=True, cnet_blocks=3).eval()
    z, tw, t, emb, mask, cond = inputs()
    cond["_hint"] = {k: torch.randn(2, 32, 16, 16) for k in ("seg", "depth", "box")}
    cond["_cls"] = {"seg": torch.randint(0, 135, (2, 128, 128)), "box": torch.randint(0, 82, (2, 128, 128))}
    with torch.no_grad():
        ref = m.tr(hidden_states=z, encoder_hidden_states=emb, encoder_attention_mask=mask, timestep=t * 1000, return_dict=False)[0]
        out, _ = m(z, tw, t, emb, mask, cond)
    assert torch.allclose(ref, out, atol=1e-6)
    m.train()
    out, _ = m(z, tw, t, emb, mask, cond)
    out.pow(2).mean().backward()
    assert all(p.grad is not None for p in m.cnet_out.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.cnet_out.parameters())


def test_compositional_guidance_reduces_to_cfg():
    """u + s_c(v_c - u) + s_t(v - v_c) with s_c == s_t is plain CFG; s_t != s_c changes the sample."""
    from twigs.sample.sample import sample
    from twigs.data.masking import null_conditions
    m = tiny_model("C")
    _nonzero_inject(m)
    z, tw, t, emb, mask, cond = inputs()
    g = torch.Generator().manual_seed(5)
    mid = (torch.randn(2, 4, 32, generator=g), torch.ones(2, 4, dtype=torch.long))
    null = (torch.zeros(2, 3, 32), torch.ones(2, 3, dtype=torch.long))
    z0 = {"rgb": z, **tw}
    kw = dict(n_steps=3, null_cond=null_conditions(cond), null_text=null, autocast=False)
    base, _ = sample(m, cond, (emb, mask), z0, cfg_scale=3.0, **kw)
    same, _ = sample(m, cond, (emb, mask), z0, cfg_scale=3.0, mid_text=mid, cfg_text=3.0, **kw)
    diff, _ = sample(m, cond, (emb, mask), z0, cfg_scale=4.5, mid_text=mid, cfg_text=2.0, **kw)
    assert torch.allclose(base["rgb"], same["rgb"], atol=1e-4)
    assert not torch.allclose(base["rgb"], diff["rgb"], atol=1e-4)
