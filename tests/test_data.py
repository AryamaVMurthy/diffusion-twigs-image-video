import math

import numpy as np
import torch

from twigs.constants import N_BOX, N_SEG, VOID
from twigs.data.geometry import crop_params, crop_label, transform_boxes
from twigs.data.rasterize import seg_pool, mode_downsample, seg_cond_from_cls, box_occupancy
from twigs.data.masking import sample_spec, spec_from_eval, build_conditions, NCELL


def test_crop_params_square_and_landscape():
    c = crop_params(640, 480)
    assert c.Hr == 512 and c.Wr == 683 and c.oy == 0 and c.ox == (683 - 512) // 2
    c = crop_params(512, 512)
    assert (c.Wr, c.Hr, c.ox, c.oy) == (512, 512, 0, 0)


def test_label_and_box_alignment():
    # a labelled rectangle and its box must land on the same pixels after the transform
    W, H = 640, 480
    lbl = np.zeros((H, W), np.uint8)
    lbl[100:200, 300:400] = 7
    c = crop_params(W, H)
    out = crop_label(lbl, c)
    ys, xs = np.nonzero(out == 7)
    b, keep = transform_boxes(np.array([[300, 100, 100, 100]]), c)
    assert keep[0]
    assert abs(xs.min() - b[0, 0]) <= 1 and abs(xs.max() + 1 - b[0, 2]) <= 1
    assert abs(ys.min() - b[0, 1]) <= 1 and abs(ys.max() + 1 - b[0, 3]) <= 1


def test_box_filtering():
    c = crop_params(640, 480)  # crops ~85px from each side horizontally
    b, keep = transform_boxes(np.array([[200, 100, 50, 50], [0, 100, 120, 50], [0, 100, 60, 50]]), c)
    assert keep.tolist() == [True, True, False]   # inside, partly outside (kept), mostly outside (dropped)
    assert (b >= 0).all() and (b <= 512).all()


def test_seg_pool_basic():
    cls = np.full((512, 512), 3, np.uint8)
    cls[:32, :32] = VOID
    cls[32:64, :16] = 5
    frac, valid = seg_pool(cls)
    assert frac.shape == (N_SEG, 16, 16) and valid.shape == (1, 16, 16)
    assert valid[0, 0, 0] == 0 and frac[:, 0, 0].sum() == 0
    assert abs(frac[5, 1, 0] - 0.5) < 1e-6 and abs(frac[3, 1, 0] - 0.5) < 1e-6
    assert np.allclose(frac[:, 5, 5].sum(), 1.0) and valid[0, 5, 5] == 1


def test_mode_downsample_and_cond_consistency():
    rng = np.random.default_rng(0)
    cls = np.repeat(np.repeat(rng.integers(0, N_SEG, (32, 32)), 16, 0), 16, 1).astype(np.uint8)
    cls[:40, :40] = VOID
    m = mode_downsample(cls, 128)
    frac64, valid64 = seg_cond_from_cls(torch.from_numpy(m)[None], out=64)
    f16 = torch.nn.functional.avg_pool2d(frac64 * valid64, 4) / torch.nn.functional.avg_pool2d(valid64, 4).clamp_min(1e-6)
    ref, _ = seg_pool(cls)
    v16 = torch.nn.functional.avg_pool2d(valid64, 4)[0, 0]
    diff = (f16[0] - torch.from_numpy(ref)).abs().sum(0)
    assert diff[v16 > 0.5].max() < 0.05


def test_box_occupancy_union_not_sum():
    boxes = torch.tensor([[[0, 0, 64, 64], [32, 0, 96, 64], [0, 0, 512, 512]]], dtype=torch.float32)
    cls = torch.tensor([[2, 2, N_BOX]])  # third is padding
    occ = box_occupancy(boxes, cls, res=512, out=16)
    assert occ.shape == (1, N_BOX, 16, 16)
    assert torch.allclose(occ[0, 2, 0, :3], torch.tensor([1.0, 1.0, 1.0]))
    assert occ[0, 2].max() <= 1.0 and occ[0, 2, 2:].sum() == 0 and occ[0, :2].sum() == 0
    # low-res rasterisation of conditions agrees with the 512 version after pooling
    occ_lo = box_occupancy(boxes, cls, res=128, out=16)
    assert torch.allclose(occ, occ_lo, atol=1e-5)


def test_box_occupancy_fractional_edges():
    boxes = torch.tensor([[[0, 0, 16, 32]]], dtype=torch.float32)
    occ = box_occupancy(boxes, torch.tensor([[0]]), res=512, out=16)
    assert abs(occ[0, 0, 0, 0].item() - 0.5) < 1e-6


def _batch(B=6, nmax=5):
    g = torch.Generator().manual_seed(0)
    n = torch.randint(1, nmax + 1, (B,), generator=g)
    return n, {
        "seg_cls128": torch.randint(0, N_SEG, (B, 128, 128), generator=g).to(torch.uint8),
        "depth64": torch.rand(B, 1, 64, 64, generator=g),
        "boxes": torch.tensor([[0, 0, 256, 256]] * nmax, dtype=torch.float32)[None].repeat(B, 1, 1),
        "box_cls": torch.randint(0, N_BOX, (B, nmax), generator=g),
    }


def test_sample_spec_distribution():
    n = torch.full((20000,), 4)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
    s = sample_spec(n, 4, g1, g2, n_caps=2)
    empty = (~s.present.any(1)).float().mean().item()
    assert abs(empty - 0.1) < 0.01
    sizes = s.present.sum(1)[s.present.any(1)]
    for k in range(1, 5):
        assert abs((sizes == k).float().mean().item() - 0.25) < 0.015
    bits = (s.present.long() * torch.tensor([1, 2, 4, 8])).sum(1)
    assert set(bits.unique().tolist()) == set(range(16))
    # partial masking: masked fraction within [0.1, 0.7] where applied
    seg = s.cellvis["seg"].view(-1, NCELL).mean(1)
    partial = seg < 1
    assert partial.any() and seg[partial].min() >= 0.29 and seg[partial].max() <= 0.91
    assert s.box_keep.sum(1).min() >= 1
    # determinism
    s2 = sample_spec(n[:50], 4, torch.Generator().manual_seed(1), torch.Generator().manual_seed(2), n_caps=2)
    assert torch.equal(s2.present, s.present[:50])


def test_build_conditions_absent_is_zero():
    n, b = _batch()
    spec = spec_from_eval([1, 2, 4, 8, 15, 6], n, 5, "full", seeds=list(range(6)))
    c = build_conditions(spec, b, "cpu")
    v, vis, p = c["seg"]
    assert v.shape == (6, 133, 64, 64) and vis.shape == (6, 1, 64, 64)
    assert p.tolist() == [0, 1, 0, 0, 1, 1]
    assert v[0].abs().sum() == 0 and vis[0].sum() == 0
    assert c["box"][0][4].sum() > 0 and c["box"][0][0].sum() == 0


def test_eval_masks_deterministic_and_aligned():
    n, b = _batch()
    s1 = spec_from_eval([15] * 6, n, 5, "cells:50", seeds=list(range(6)))
    s2 = spec_from_eval([15] * 6, n, 5, "cells:50", seeds=list(range(6)))
    assert torch.equal(s1.cellvis["seg"], s2.cellvis["seg"])
    assert abs(s1.cellvis["seg"].mean().item() - 0.5) < 0.01
    c = build_conditions(s1, b, "cpu")
    vis = c["depth"][1]
    blocks = vis.unfold(2, 4, 4).unfold(3, 4, 4)
    assert (blocks.amax((-1, -2)) == blocks.amin((-1, -2))).all()
    s3 = spec_from_eval([8] * 6, n, 5, "boxes:50", seeds=list(range(6)))
    kept = s3.box_keep.sum(1)
    assert (kept >= 1).all() and (kept <= n).all() and (kept < n)[n > 1].all()


def test_null_conditions_with_hints_and_class_maps():
    from twigs.data.masking import null_conditions
    n, b = _batch()
    b.update({f"hint_{m}": torch.randn(6, 32, 16, 16) for m in ("seg", "depth", "box")})
    spec = spec_from_eval([15] * 6, n, 5, "full", seeds=list(range(6)))
    c = build_conditions(spec, b, "cpu")
    assert set(c["_hint"]) == {"seg", "depth", "box"} and set(c["_cls"]) == {"seg", "box"}
    z = null_conditions(c)
    assert all(z[m][2].sum() == 0 for m in ("seg", "depth", "box"))
    assert all(h.abs().sum() == 0 for h in z["_hint"].values())
    assert (z["_cls"]["seg"] == 134).all() and (z["_cls"]["box"] == 81).all()


def test_class_text_source_routing():
    from twigs.data.masking import class_text_source
    from twigs.data.preprocess import class_list_text
    pres = torch.tensor([[1, 1, 0, 1], [0, 1, 0, 1], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.bool)
    assert class_text_source(pres).tolist() == [0, 1, 2, 0]   # caption wins; seg list, then box list, else null
    assert class_list_text(["wall-other-merged", "person", "bed"], [1, 2, 0]) == "a photo containing: person, bed, wall"


def test_class_text_append_routing():
    from twigs.data.masking import class_text_source
    pres = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 1], [1, 0, 1, 0]], dtype=torch.bool)
    assert class_text_source(pres, with_caption=True).tolist() == [1, 2, 0]
    assert class_text_source(pres).tolist() == [0, 0, 0]


def test_sample_spec_no_box():
    """R5: with allowed=(text, seg, depth) box is never supplied and all 7 non-empty subsets occur."""
    n = torch.full((5000,), 4)
    s = sample_spec(n, 4, torch.Generator().manual_seed(1), torch.Generator().manual_seed(2), n_caps=2, allowed=(0, 1, 2))
    assert not s.present[:, 3].any()
    bits = (s.present.long() * torch.tensor([1, 2, 4, 8])).sum(1)
    assert set(bits.unique().tolist()) == set(range(8))
    sizes = s.present.sum(1)[s.present.any(1)]
    for k in range(1, 4):
        assert abs((sizes == k).float().mean().item() - 1 / 3) < 0.03
