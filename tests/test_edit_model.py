import torch
import pytest
from tests.test_model_tiny import tiny_sana
from twigs.model.sana import add_lora
from twigs.edit.model import EditModel, widen_patch_embed, gauss_heatmaps, LOWRES


def _model(twig):
    tr = add_lora(tiny_sana())
    widen_patch_embed(tr)
    tr.patch_embed.proj.requires_grad_(True)
    return EditModel(tr, twig=twig).eval()


def _inputs(B=2):
    g = torch.Generator().manual_seed(0)
    z, src = torch.randn(B, 32, 16, 16, generator=g), torch.randn(B, 32, 16, 16, generator=g)
    cond = {"src_mask": torch.rand(B, 1, 64, 64, generator=g), "_hint": {m: torch.randn(B, 32, 16, 16, generator=g) for m in ("mask", "box", "pose")}}
    for m, c in LOWRES.items():
        cond[m] = (torch.rand(B, c, 64, 64, generator=g), torch.ones(B, 1, 64, 64), torch.ones(B))
    return z, src, torch.tensor([0.3, 0.8]), torch.randn(B, 5, 32, generator=g), torch.ones(B, 5, dtype=torch.long), cond


@pytest.mark.parametrize("twig", [False, True])
def test_edit_zero_init_equals_sana_without_source(twig):
    m = _model(twig)
    ref_tr = tiny_sana()
    z, src, t, emb, mask, cond = _inputs()
    with torch.no_grad():
        ref = ref_tr(hidden_states=z, encoder_hidden_states=emb, encoder_attention_mask=mask, timestep=t * 1000, return_dict=False)[0]
        out, vt = m(z, src, t, emb, mask, cond, z_twig=torch.randn(2, 1, 16, 16) if twig else None)
    assert torch.allclose(ref, out, atol=1e-6)      # source channels and conditions start silent
    assert (vt is not None) == twig


def test_source_and_conditions_get_gradients():
    m = _model(True).train()
    z, src, t, emb, mask, cond = _inputs()
    out, vt = m(z, src, t, emb, mask, cond, z_twig=torch.randn(2, 1, 16, 16))
    (out.pow(2).mean() + vt.pow(2).mean()).backward()
    w = m.tr.patch_embed.proj.weight.grad
    assert w is not None and w[:, 32:].abs().sum() > 0
    assert all(p.grad is not None for p in m.inject.parameters())


def test_late_feedback_gate():
    m = _model(True)
    with torch.no_grad():
        for lin in m.inject:
            torch.nn.init.normal_(lin.weight, std=0.05)
    z, src, t, emb, mask, cond = _inputs()
    t = torch.tensor([0.9, 0.9])
    with torch.no_grad():
        a, _ = m(z, src, t, emb, mask, cond, z_twig=torch.zeros(2, 1, 16, 16))
        b, _ = m(z, src, t, emb, mask, cond, z_twig=torch.ones(2, 1, 16, 16) * 3)
    assert torch.allclose(a, b)          # t >= 0.6: twig not injected


def test_heatmaps():
    kp = torch.zeros(1, 17, 3)
    kp[0, 0] = torch.tensor([256.0, 256.0, 0.9])
    hm = gauss_heatmaps(kp, torch.tensor([True]))
    assert hm.shape == (1, 17, 64, 64) and hm[0, 0].max() > 0.8 and hm[0, 1].sum() == 0


def test_token_mode_zero_init_equals_sana_on_noisy_half():
    tr = add_lora(tiny_sana())
    m = EditModel(tr, twig=False, src_mode="token").eval()
    z, src, t, emb, mask, cond = _inputs()
    with torch.no_grad():
        ref = tiny_sana()(hidden_states=torch.cat([z, src], 3), encoder_hidden_states=emb, encoder_attention_mask=mask,
                          timestep=t * 1000, return_dict=False)[0][..., :16]
        out, _ = m(z, src, t, emb, mask, cond)
    assert out.shape == z.shape and torch.allclose(ref, out, atol=1e-6)


def test_both_mode_zero_init_equals_sana_on_noisy_half():
    tr = add_lora(tiny_sana())
    widen_patch_embed(tr)
    m = EditModel(tr, twig=False, src_mode="both").eval()
    z, src, t, emb, mask, cond = _inputs()
    with torch.no_grad():
        ref = tiny_sana()(hidden_states=torch.cat([z, src], 3), encoder_hidden_states=emb, encoder_attention_mask=mask,
                          timestep=t * 1000, return_dict=False)[0][..., :16]
        out, _ = m(z, src, t, emb, mask, cond)
    assert torch.allclose(ref, out, atol=1e-6)
