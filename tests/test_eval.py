import numpy as np
import torch

from twigs.eval.metrics import seg_inter_union, miou, match_boxes, depth_align, spearman, ap50, kid
from twigs.eval.bootstrap import paired_bootstrap, mean_stat, ratio_stat, miou_stat
from twigs.eval.manifest import main_rows, finalize, shard, debug_rows


def test_seg_inter_union_ignores_void_and_invisible():
    gt = torch.tensor([[0, 0, 1, 255]])
    pred = torch.tensor([[0, 1, 1, 0]])
    keep = torch.tensor([[True, True, True, True]])
    i, u = seg_inter_union(pred, gt, keep, n=3)
    assert i.tolist() == [1, 1, 0] and u.tolist() == [2, 2, 0]
    assert abs(miou(i.numpy(), u.numpy()) - 0.5) < 1e-9
    keep[0, 1] = False
    i, u = seg_inter_union(pred, gt, keep, n=3)
    assert i.tolist() == [1, 1, 0] and u.tolist() == [1, 1, 0]


def test_match_boxes_class_aware_one_to_one():
    gt = torch.tensor([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=torch.float32)
    gc = torch.tensor([1, 2])
    pb = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], dtype=torch.float32)
    pc = torch.tensor([1, 1, 3])   # duplicate for class 1, wrong class for the second
    n, m, s = match_boxes(pb, pc, gt, gc)
    assert (n, m) == (2, 1) and abs(s - 1.0) < 1e-6


def test_depth_alignment_affine_invariant():
    g = torch.Generator().manual_seed(0)
    p = torch.rand(64, 64, generator=g)
    ref = 0.3 * p + 0.2
    keep = torch.ones(64, 64, dtype=torch.bool)
    rmse, rho = depth_align(p, ref, keep)
    assert rmse < 1e-6 and rho > 0.999
    rmse, rho = depth_align(-p, ref, keep)   # wrong sign -> a clipped at 0
    assert rho < -0.999 and rmse > 0.05
    assert abs(spearman(torch.arange(10.0), torch.arange(10.0) ** 3) - 1) < 1e-9


def test_ap50_perfect_and_empty():
    gb = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    dets = [(gb.clone(), torch.tensor([0.9]), torch.tensor([0]))]
    assert abs(ap50(dets, [(gb, torch.tensor([0]))], 2) - 1.0) < 1e-6
    assert ap50([(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long))], [(gb, torch.tensor([0]))], 2) == 0.0


def test_kid_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(400, 16)), rng.normal(size=(400, 16))
    c = rng.normal(loc=1.0, size=(400, 16))
    assert abs(kid(a, b, subsets=10, subset_size=200)[0]) < 0.05
    assert kid(a, c, subsets=10, subset_size=200)[0] > 0.5


def test_bootstrap_coverage_and_pooled():
    rng = np.random.default_rng(1)
    hits = 0
    for k in range(60):
        x = rng.normal(0.3, 1.0, 100)
        _, lo, hi = paired_bootstrap(mean_stat, x, n_ids=100, B=300, seed=k)
        hits += lo <= 0.3 <= hi
    assert hits >= 50
    num, den = np.array([1, 2, 3.0]), np.array([2, 2, 4.0])
    assert abs(ratio_stat((num, den), np.arange(3)) - 0.75) < 1e-9
    I, U = np.array([[1, 0], [1, 0]]), np.array([[2, 0], [2, 1]])
    assert abs(miou_stat((I, U), np.arange(2)) - 0.25) < 1e-9


def test_manifest_pairing_and_sharding():
    test = list(range(100, 300))
    rows, sha = finalize(main_rows(test, 3.0, test[:50], test[:20], test[:10], list(range(5000, 6000))))
    _, sha2 = finalize(main_rows(test, 3.0, test[:50], test[:20], test[:10], list(range(5000, 6000))))
    assert sha == sha2
    main = [r for r in rows if r["group"] == "main"]
    assert len(main) == 9000
    seeds = {}
    for r in main:
        seeds.setdefault(r["image_id"], set()).add(r["seed"])
    assert all(len(v) == 1 for v in seeds.values())   # same noise across variants and subsets
    parts = [shard(rows, 4, k) for k in range(4)]
    assert sum(len(p) for p in parts) == len(rows)
    assert len({r["row"] for p in parts for r in p}) == len(rows)
    assert len(debug_rows(list(range(10)))) == 600
