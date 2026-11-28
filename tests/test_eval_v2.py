import torch
from twigs.constants import VOID
from twigs.eval.v2 import confusion, inter_union, grid_labels, class_agnostic_iou, hallucination, parse_json


def test_grid_labels_majority_and_void():
    lab = torch.zeros(64, 64, dtype=torch.long)
    lab[:, 32:] = 3
    lab[:16, :16] = VOID
    g = grid_labels(lab, 2)
    assert g.tolist() == [[0, 3], [0, 3]]
    lab2 = torch.full((64, 64), VOID, dtype=torch.long)
    assert (grid_labels(lab2, 4) == VOID).all()


def test_class_agnostic_iou_ignores_class():
    gt = torch.zeros(10, 10, dtype=torch.long)
    gt[:, 5:] = 1
    pred = gt.clone() + 5            # perfect geometry, every class wrong
    keep = torch.ones(10, 10, dtype=torch.bool)
    c = confusion(pred, gt, keep)
    i, u = inter_union(c)
    assert i.sum() == 0
    assert abs(class_agnostic_iou(c) - 1.0) < 1e-6


def test_hallucination_respects_ref_and_caption():
    names = ["person", "dog", "wall-other-merged", "sky-other-merged"] + [f"c{i}" for i in range(129)]
    pred = torch.zeros(10, 10, dtype=torch.long)
    pred[:5] = 1
    pred[9, 9] = 3
    h, f = hallucination(pred, {0}, "a man with his dog", names)
    assert h == [] and f == 0
    h, f = hallucination(pred, {0}, "a man in a park", names)
    assert h == ["dog"] and abs(f - 0.5) < 1e-6


def test_parse_json_robust():
    d = parse_json('Sure! {"legible": 4, "artifacts": "5", "nonexistent_objects": false, "main_objects": ["car", "road"]}')
    assert d["vlm_legible"] == 4 and d["vlm_artifacts"] == 5 and d["vlm_nonexistent_objects"] == 0 and d["vlm_objects"] == "car|road"
    assert parse_json("garbage")["vlm_raw_ok"] == 0
