"""Trainer end-to-end on CPU with a tiny Sana and a fake cache; resume must reproduce the uninterrupted run."""
import json

import pytest
import torch

from twigs.config import TrainConfig
from twigs.constants import N_SEG, N_BOX
from twigs.data.store import save_shard

pytest.importorskip("diffusers")


def fake_shard(path, n, n_caps, seed):
    g = torch.Generator().manual_seed(seed)
    seg = torch.rand(n, N_SEG, 16, 16, generator=g)
    t = dict(latent=torch.randn(n, 32, 16, 16, generator=g), seg_frac=(seg / seg.sum(1, keepdim=True)).half(),
             seg_valid=torch.ones(n, 1, 16, 16).half(), seg_cls128=torch.randint(0, N_SEG, (n, 128, 128), generator=g).to(torch.uint8),
             depth=torch.rand(n, 1, 16, 16, generator=g).half(), depth64=torch.rand(n, 1, 64, 64, generator=g).half(),
             box_occ=torch.rand(n, N_BOX, 16, 16, generator=g).half(),
             boxes=torch.tensor([[10.0, 10, 200, 200], [100, 50, 400, 300], [0, 0, 0, 0]]).repeat(n, 1, 1),
             box_cls=torch.tensor([3, 7, N_BOX]).repeat(n, 1), n_boxes=torch.full((n,), 2),
             image_id=torch.arange(n) + seed * 1000)
    text = [[torch.randn(5 + i % 3, 32, generator=g).to(torch.bfloat16) for _ in range(n_caps)] for i in range(n)]
    save_shard(str(path), t, text, dict(n=n, n_caps=n_caps, captions={str(int(i)): ["a"] * n_caps for i in t["image_id"]}))
    from safetensors.torch import save_file
    save_file({**{f"hint_{m}": torch.randn(n, 32, 16, 16, generator=g).half() for m in ("seg", "depth", "box")},
               "image_id": t["image_id"]}, str(path / "hints.safetensors"))
    torch.save(dict(compact=torch.zeros(1, 32, dtype=torch.bfloat16)), str(path / "null.pt"))


@pytest.fixture()
def tiny(monkeypatch, tmp_path):
    from tests.test_model_tiny import tiny_sana
    from twigs.model.sana import add_lora
    from twigs.model.twig_model import TwigModel
    import twigs.train.loop as loop

    def build(variant, twigs=None, device="cpu", lora_rank=8, **kw):
        torch.manual_seed(0)
        m = TwigModel(add_lora(tiny_sana(), rank=lora_rank), variant, twigs=twigs or ("seg", "depth", "box"), **kw)
        return m
    monkeypatch.setattr(loop, "build_model", build)
    for k in range(2):
        fake_shard(tmp_path / f"train_{k}", 12, 2, k)
    fake_shard(tmp_path / "val", 6, 5, 9)
    return tmp_path


def _cfg(**kw):  # noqa
    c = dict(variant="C", batch=4, steps=10, warmup=2, log_every=1, gradscale_every=3, ckpt_steps=[6], val_n=4)
    c.update(kw)
    return TrainConfig(**c)


def _losses(path):
    return [json.loads(l)["loss"] for l in open(path) if '"loss"' in l]


@pytest.mark.parametrize("variant", ["A", "C"])
def test_trainer_runs_and_resumes(tiny, variant):
    from twigs.train.loop import Trainer
    tr_paths = [str(tiny / "train_0"), str(tiny / "train_1")]
    a = Trainer(_cfg(variant=variant), tr_paths, [str(tiny / "val")], str(tiny / f"full_{variant}"), device="cpu")
    a.run(10, samples=False)
    full = _losses(tiny / f"full_{variant}" / "metrics.jsonl")
    assert len(full) == 10 and all(map(lambda x: x == x, full))
    rec = [json.loads(l) for l in open(tiny / f"full_{variant}" / "metrics.jsonl")]
    assert any("val_all4_rgb" in r for r in rec)
    if variant == "C":
        assert any("gscale_seg" in r for r in rec) and any("inj_ratio9" in r for r in rec)
    b = Trainer(_cfg(variant=variant), tr_paths, [str(tiny / "val")], str(tiny / f"res_{variant}"), device="cpu")
    b.load(str(tiny / f"full_{variant}" / "ckpt_6.pt"))
    assert b.step == 6
    b.run(10, samples=False)
    resumed = _losses(tiny / f"res_{variant}" / "metrics.jsonl")
    assert len(resumed) == 4
    for x, y in zip(full[6:], resumed):
        assert abs(x - y) < 1e-5 * max(1, abs(x)), (full[6:], resumed)


def test_matched_streams_across_variants(tiny):
    """A and C must see identical batches, t, rgb noise and masks (D13)."""
    from twigs.train.loop import Trainer
    tr_paths = [str(tiny / "train_0"), str(tiny / "train_1")]
    out = {}
    for v in ("A", "C"):
        t = Trainer(_cfg(variant=v), tr_paths, [str(tiny / "val")], str(tiny / f"m_{v}"), device="cpu")
        idx = t._next_idx(4)
        from twigs.data.masking import sample_spec
        from twigs.train.loss import sample_t
        spec = sample_spec(t.store.t["n_boxes"][idx], t.store.nmax, t.streams["mask"], t.streams["caption"], t.store.n_caps)
        ts = sample_t(4, t.streams["t"])
        eps = t.draw_noise(4)
        out[v] = (idx, spec.present, ts, eps["rgb"], eps["seg"])
    for x, y in zip(out["A"], out["C"]):
        assert torch.equal(x, y)


def test_trainer_stopgrad_runs(tiny):
    from twigs.train.loop import Trainer
    tr_paths = [str(tiny / "train_0"), str(tiny / "train_1")]
    t = Trainer(_cfg(variant="C", twig_stopgrad=True, steps=4, ckpt_steps=[4]), tr_paths, [str(tiny / "val")], str(tiny / "sg"), device="cpu")
    t.run(4, samples=False)
    rec = [json.loads(l) for l in open(tiny / "sg" / "metrics.jsonl")]
    assert any(r.get("gscale_seg") == 0.0 for r in rec)


def test_trainer_hints_and_class_emb(tiny):
    from twigs.train.loop import Trainer
    tr_paths = [str(tiny / "train_0"), str(tiny / "train_1")]
    t = Trainer(_cfg(variant="A", hints=True, class_emb=True, steps=4, ckpt_steps=[4]), tr_paths, [str(tiny / "val")],
                str(tiny / "h"), device="cpu")
    assert "hint_seg" in t.store.t and hasattr(t.model, "hint_proj") and "seg" not in t.model.fixed_enc
    t.run(4, samples=False)
    rec = [json.loads(l) for l in open(tiny / "h" / "metrics.jsonl")]
    assert any(r.get("gn_hint_proj", 0) > 0 for r in rec) and any(r.get("gn_cls_enc", 0) > 0 for r in rec)
