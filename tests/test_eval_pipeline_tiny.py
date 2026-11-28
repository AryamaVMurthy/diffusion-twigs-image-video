"""Runner + report end to end on CPU with a tiny model, fake VAE and fake evaluators."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from twigs.constants import N_SEG, N_BOX
from tests.test_trainer_tiny import fake_shard

pytest.importorskip("diffusers")


class FakeEval:
    def __init__(self, *a, **k):
        pass

    def seg(self, img):
        return (img[:, 0].long() % N_SEG)

    def boxes(self, img):
        return [(torch.tensor([[10.0, 10, 200, 200]]), torch.tensor([0.9]), torch.tensor([3])) for _ in range(img.shape[0])]

    def inv_depth(self, img):
        return img.float().mean(1) + 1

    def clip_score(self, img, texts):
        return torch.full((img.shape[0],), 25.0)

    def inception(self, img):
        return img.float().flatten(1)[:, :64] / 255 + torch.randn(img.shape[0], 64) * 0.01


class FakeVAE(torch.nn.Module):
    def decode(self, z):
        x = torch.nn.functional.interpolate(z[:, :3].float(), size=(512, 512)).tanh()
        return SimpleNamespace(sample=x)


@pytest.fixture()
def env(monkeypatch, tmp_path):
    from tests.test_model_tiny import tiny_sana
    from twigs.model.sana import add_lora
    from twigs.model.twig_model import TwigModel
    import twigs.eval.run as run
    import twigs.eval.evaluators as ev
    import twigs.model.sana as sana
    monkeypatch.setattr(ev, "Evaluators", FakeEval)
    monkeypatch.setattr(sana, "load_vae", lambda device="cpu": FakeVAE())

    def load_variant(v, ckpts, device):
        torch.manual_seed(0)
        return TwigModel(add_lora(tiny_sana()), "A" if v in ("A", "sana") else v[0]).eval()
    monkeypatch.setattr(run, "load_variant", load_variant)
    fake_shard(tmp_path / "val", 6, 5, 3)
    ids = list(range(3000, 3006))
    ref = tmp_path / "ref512"
    kidd = tmp_path / "kid"
    ref.mkdir(), kidd.mkdir()
    rng = np.random.default_rng(0)
    for i in ids:
        np.savez(ref / f"{i}.npz", seg_cls512=rng.integers(0, N_SEG, (512, 512)).astype(np.uint8),
                 depth512=rng.random((512, 512)).astype(np.float16),
                 boxes=np.array([[10.0, 10, 200, 200], [100, 50, 400, 300]], np.float32), box_cls=np.array([3, 7]))
        Image.fromarray(rng.integers(0, 255, (512, 512, 3)).astype(np.uint8)).save(ref / f"{i}.png")
    kid_ids = list(range(9000, 9030))
    for i in kid_ids:
        Image.fromarray(rng.integers(0, 255, (512, 512, 3)).astype(np.uint8)).save(kidd / f"{i}.png")
    splits = dict(seg_names=[f"c{i}" for i in range(N_SEG)], box_names=[f"b{i}" for i in range(N_BOX)],
                  splits=dict(debug=ids[:2], pilot=ids[:4], test=ids, reserve=[]))
    json.dump(splits, open(tmp_path / "splits.json", "w"))
    return tmp_path, ids, kid_ids, splits


def _run(tmp, rows, kind, splits, cfg=3.0):
    from twigs.eval.manifest import finalize
    from twigs.eval.run import Runner
    from twigs.eval.report import build_report
    rows, sha = finalize(rows)
    base = tmp / f"eval_{kind}"
    base.mkdir()
    json.dump(dict(rows=rows, sha256=sha, kind=kind, cfg=cfg), open(base / "manifest.json", "w"))
    r = Runner([str(tmp / "val")], str(tmp / "ref512"), str(tmp / "kid"), str(base), splits, {}, device="cpu", bs=8)
    r.run(rows)
    r.save(str(base / "scores" / "shard_00"))
    return build_report(str(base), str(tmp / "splits.json"), str(tmp / "ref512")), base


def test_main_pipeline(env):
    from twigs.eval import manifest as M
    tmp, ids, kid_ids, splits = env
    M.ALL15[:] = [1, 2, 15]          # shrink for speed (restored below)
    try:
        rows = M.main_rows(ids, 3.0, ids[:4], ids[:2], ids[:2], kid_ids)
        rows = [r for r in rows if r["group"] != "partial" or r["subset"] in (2, 8)]
        summary, base = _run(tmp, rows, "main", splits)
    finally:
        M.ALL15[:] = list(range(1, 16))
    rep = base / "report"
    for f in ("cells_main.csv", "diffs_main.csv", "modality_summary.csv", "feedback_interventions.csv",
              "partial_masking.csv", "ceilings.csv", "kid.csv", "ap50.csv", "trajectory.csv", "contact_main.jpg",
              "preference.html", "baseline_text_only.csv", "unprovided_agreement.csv", "main_by_subset.png"):
        assert (rep / f).exists(), f
    import pandas as pd
    cells = pd.read_csv(rep / "cells_main.csv")
    assert set(cells.variant) == {"A", "B", "C"} and {"clip", "miou", "box_recall"} <= set(cells.metric)
    assert (pd.read_csv(rep / "ap50.csv").ap50 >= 0).all()
    assert len(pd.read_csv(rep / "kid.csv")) >= 1
    assert os.path.exists(base / "gen" / "traj")


def test_sweep_and_debug(env):
    from twigs.eval import manifest as M
    tmp, ids, kid_ids, splits = env
    M.PILOT7[:] = [1, 15]
    try:
        summary, _ = _run(tmp, M.pilot_sweep_rows(ids[:4]), "pilot_sweep", splits)
    finally:
        M.PILOT7[:] = [1, 2, 4, 8, 3, 5, 15]
    assert summary["best_cfg"] in (1.0, 2.0, 3.0, 4.5)
    M.ALL15[:] = [15]
    try:
        summary, base = _run(tmp, M.debug_rows(ids[:2]), "debug", splits)
    finally:
        M.ALL15[:] = list(range(1, 16))
    assert (base / "report" / "cells.csv").exists()


def test_followup_pipeline(env):
    from twigs.eval import manifest as M
    tmp, ids, kid_ids, splits = env
    M.ALL15[:] = [2, 15]
    M.D5[:] = [15]
    try:
        summary, base = _run(tmp, M.followup_rows(ids, 3.0, kid_ids), "followup", splits)
    finally:
        M.ALL15[:] = list(range(1, 16))
        M.D5[:] = [15, 2, 4, 8, 3]
    for f in ("cells_followup.csv", "diffs_followup.csv", "modality_diffs.csv", "feedback_interventions.csv", "kid.csv"):
        assert (base / "report" / f).exists(), f
