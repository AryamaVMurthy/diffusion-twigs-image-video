"""High-resolution condition hints (plan R1/H1): render seg/depth/boxes at 512 px and encode them with the frozen DC-AE."""
import numpy as np
import torch
from PIL import Image, ImageDraw

from twigs.constants import N_SEG, N_BOX, VOID, VAE_SCALE

SEG_PAL = np.random.default_rng(7).integers(30, 256, (N_SEG + 1, 3)).astype(np.uint8)
SEG_PAL[N_SEG] = 0
BOX_PAL = np.random.default_rng(11).integers(40, 256, (N_BOX + 1, 3)).astype(np.uint8)
HINTS = ("seg", "depth", "box")


def render_seg(cls512: np.ndarray) -> np.ndarray:
    lab = cls512.astype(np.int64).copy()
    lab[lab == VOID] = N_SEG
    return SEG_PAL[lab]


def render_depth(depth512: np.ndarray) -> np.ndarray:
    g = (np.clip(depth512.astype(np.float32), 0, 1) * 255).astype(np.uint8)
    return np.stack([g] * 3, -1)


def render_boxes(boxes: np.ndarray, cls: np.ndarray, size: int = 512) -> np.ndarray:
    """Filled class tint (larger boxes first so small ones stay visible) plus a 4 px class-coloured outline."""
    im = Image.new("RGB", (size, size), (0, 0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    order = np.argsort(-((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))) if len(boxes) else []
    for k in order:
        x1, y1, x2, y2 = boxes[k].tolist()
        c = tuple(int(v) for v in BOX_PAL[int(cls[k])])
        d.rectangle([x1, y1, x2, y2], fill=c + (110,), outline=c + (255,), width=4)
    return np.asarray(im)


@torch.no_grad()
def encode_hints(vae, imgs_u8: torch.Tensor) -> torch.Tensor:
    """(B,512,512,3) uint8 -> (B,32,16,16) scaled DC-AE latents."""
    x = imgs_u8.to(next(vae.parameters()).device).permute(0, 3, 1, 2).float() / 127.5 - 1
    return vae.encode(x).latent * VAE_SCALE


def box_class_map(boxes: torch.Tensor, cls: torch.Tensor, res: int = 128, img: int = 512, n: int = N_BOX) -> torch.Tensor:
    """(B,N,4) xyxy, (B,N) cls (n = padding/removed) -> (B,res,res) long class-id map, smaller boxes on top, n = none."""
    B, N, _ = boxes.shape
    dev = boxes.device
    out = torch.full((B, res, res), n, dtype=torch.long, device=dev)
    if N == 0:
        return out
    s = res / img
    area = (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])
    order = torch.argsort(area.masked_fill(cls >= n, -1), dim=1, descending=True)   # paint large first
    ys = torch.arange(res, device=dev).float() + 0.5
    for j in range(N):
        idx = order[:, j]
        b = boxes[torch.arange(B), idx] * s
        c = cls[torch.arange(B), idx]
        inside = ((ys[None, :, None] >= b[:, 1, None, None]) & (ys[None, :, None] < b[:, 3, None, None]) &
                  (ys[None, None, :] >= b[:, 0, None, None]) & (ys[None, None, :] < b[:, 2, None, None]) &
                  (c < n)[:, None, None])
        out = torch.where(inside, c[:, None, None].expand(-1, res, res), out)
    return out
