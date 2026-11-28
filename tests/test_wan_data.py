"""R4 data export on a synthetic video tree."""
import numpy as np
import pytest
from PIL import Image


def test_export_pngs_framing(tmp_path):
    from twigs.wan.data import export_pngs, remap, key_of
    from twigs.edit.labels import crop_resize
    root = tmp_path / "video"
    (root / "ytvos/train/JPEGImages/v1").mkdir(parents=True)
    (root / "ytvos/train/Annotations/v1").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for f in ("00000", "00005"):
        Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)).save(root / f"ytvos/train/JPEGImages/v1/{f}.jpg")
        a = np.zeros((720, 1280), np.uint8)
        a[100:300, 400:600] = 2
        Image.fromarray(a).save(root / f"ytvos/train/Annotations/v1/{f}.png")
    p = dict(vid="v1", oid=2, src="00000", tgt="00005", crop=[280, 0, 720],
             src_path="/data/video/ytvos/train/JPEGImages/v1/00000.jpg", tgt_path="/data/video/ytvos/train/JPEGImages/v1/00005.jpg",
             ann_src="/data/video/ytvos/train/Annotations/v1/00000.png", ann_tgt="/data/video/ytvos/train/Annotations/v1/00005.png")
    assert remap(p["src_path"], str(root)) == str(root / "ytvos/train/JPEGImages/v1/00000.jpg")
    with pytest.raises(AssertionError):
        remap("/elsewhere/x.jpg", str(root))
    out = tmp_path / "png"
    export_pngs([p], str(root), str(out), workers=2)
    k = key_of(p)
    s = np.asarray(Image.open(out / f"{k}_src.png"))
    ref = np.asarray(crop_resize(Image.open(root / "ytvos/train/JPEGImages/v1/00000.jpg").convert("RGB"), p["crop"]))
    assert s.shape == (512, 512, 3) and np.array_equal(s, ref)
    m = np.load(out / f"{k}_masks.npz")
    ys, xs = np.nonzero(m["src"])
    assert m["src"].shape == (512, 512) and xs.min() == round((400 - 280) * 512 / 720) and ys.min() == round(100 * 512 / 720)
