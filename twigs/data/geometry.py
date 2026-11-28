"""Resize-shorter-side + center-crop geometry shared by RGB, panoptic maps and boxes."""
from dataclasses import dataclass

import numpy as np
from PIL import Image

from twigs.constants import RES


@dataclass(frozen=True)
class Crop:
    W: int
    H: int
    s: float
    Wr: int
    Hr: int
    ox: int
    oy: int


def crop_params(W: int, H: int, res: int = RES) -> Crop:
    s = res / min(W, H)
    Wr, Hr = max(res, round(W * s)), max(res, round(H * s))
    return Crop(W, H, s, Wr, Hr, (Wr - res) // 2, (Hr - res) // 2)


def crop_rgb(img: Image.Image, c: Crop, res: int = RES) -> Image.Image:
    img = img.convert("RGB").resize((c.Wr, c.Hr), Image.BICUBIC, reducing_gap=None)
    return img.crop((c.ox, c.oy, c.ox + res, c.oy + res))


def crop_label(lbl: np.ndarray, c: Crop, res: int = RES) -> np.ndarray:
    """Nearest-neighbour resize + crop of an integer label map (H, W)."""
    ys = np.floor((np.arange(c.oy, c.oy + res) + 0.5) * c.H / c.Hr).astype(np.int64).clip(0, c.H - 1)
    xs = np.floor((np.arange(c.ox, c.ox + res) + 0.5) * c.W / c.Wr).astype(np.int64).clip(0, c.W - 1)
    return lbl[ys[:, None], xs[None, :]]


def transform_boxes(boxes_xywh: np.ndarray, c: Crop, res: int = RES, min_keep: float = 0.25, min_side: float = 2.0):
    """COCO [x,y,w,h] -> cropped [x1,y1,x2,y2] clipped to [0,res]; returns (boxes, keep_mask)."""
    b = np.asarray(boxes_xywh, dtype=np.float64).reshape(-1, 4)
    sx, sy = c.Wr / c.W, c.Hr / c.H
    x1 = b[:, 0] * sx - c.ox
    y1 = b[:, 1] * sy - c.oy
    x2 = (b[:, 0] + b[:, 2]) * sx - c.ox
    y2 = (b[:, 1] + b[:, 3]) * sy - c.oy
    area = (x2 - x1) * (y2 - y1)
    cx1, cy1 = np.clip(x1, 0, res), np.clip(y1, 0, res)
    cx2, cy2 = np.clip(x2, 0, res), np.clip(y2, 0, res)
    carea = np.clip(cx2 - cx1, 0, None) * np.clip(cy2 - cy1, 0, None)
    keep = (carea >= min_keep * np.maximum(area, 1e-9)) & ((cx2 - cx1) >= min_side) & ((cy2 - cy1) >= min_side)
    return np.stack([cx1, cy1, cx2, cy2], 1).astype(np.float32), keep
