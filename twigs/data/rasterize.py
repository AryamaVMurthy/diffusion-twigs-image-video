"""Area pooling of segmentation and box occupancy. Torch implementations work on CPU and GPU."""
import numpy as np
import torch
import torch.nn.functional as F

from twigs.constants import N_SEG, N_BOX, VOID, GRID, RES


def seg_pool(cls: np.ndarray, grid: int = GRID, n: int = N_SEG):
    """cls: (R,R) uint8 with VOID. Returns frac (n,grid,grid) over valid pixels and valid (1,grid,grid)."""
    R = cls.shape[0]
    k = R // grid
    lab = cls.astype(np.int64)
    lab[lab == VOID] = n
    yy, xx = np.meshgrid(np.arange(R) // k, np.arange(R) // k, indexing="ij")
    cell = yy * grid + xx
    counts = np.bincount((cell * (n + 1) + lab).ravel(), minlength=grid * grid * (n + 1)).reshape(grid * grid, n + 1)
    validc = counts[:, :n].sum(1)
    frac = counts[:, :n] / np.maximum(validc, 1)[:, None]
    valid = validc / (k * k)
    return (frac.T.reshape(n, grid, grid).astype(np.float32), valid.reshape(1, grid, grid).astype(np.float32))


def mode_downsample(cls: np.ndarray, out: int = 128, n: int = N_SEG) -> np.ndarray:
    """Most frequent label (void counted as a label) per (R/out)^2 block."""
    R = cls.shape[0]
    k = R // out
    lab = cls.astype(np.int64)
    lab[lab == VOID] = n
    yy, xx = np.meshgrid(np.arange(R) // k, np.arange(R) // k, indexing="ij")
    cell = yy * out + xx
    counts = np.bincount((cell * (n + 1) + lab).ravel(), minlength=out * out * (n + 1)).reshape(out * out, n + 1)
    m = counts.argmax(1)
    m[m == n] = VOID
    return m.reshape(out, out).astype(np.uint8)


def seg_cond_from_cls(cls128: torch.Tensor, out: int = 64, n: int = N_SEG):
    """cls128: (B,128,128) uint8 -> frac (B,n,out,out) over valid pixels, valid (B,1,out,out)."""
    lab = cls128.long().clone()
    lab[lab == VOID] = n
    oh = F.one_hot(lab, n + 1).permute(0, 3, 1, 2).float()
    k = cls128.shape[-1] // out
    pooled = F.avg_pool2d(oh, k)
    valid = 1.0 - pooled[:, n:n + 1]
    frac = pooled[:, :n] / valid.clamp_min(1e-6)
    frac = torch.where(valid > 0, frac, torch.zeros_like(frac))
    return frac, valid


def box_occupancy(boxes: torch.Tensor, cls: torch.Tensor, res: int, out: int, n: int = N_BOX, img: int = RES):
    """Per-class union occupancy.

    boxes: (B,N,4) xyxy in image pixels [0,img]; cls: (B,N) long in [0,n] where n = padding/removed.
    Coverage of each box on a res x res grid is exact (separable interval overlap); union within a class
    uses max; result is avg-pooled to out x out. Returns (B,n,out,out).
    """
    B, N, _ = boxes.shape
    dev = boxes.device
    step = img / res
    e = torch.arange(res + 1, device=dev, dtype=torch.float32) * step
    lo, hi = e[:-1], e[1:]
    x1, y1, x2, y2 = [boxes[..., i:i + 1].float() for i in range(4)]
    ox = (torch.minimum(x2, hi) - torch.maximum(x1, lo)).clamp(0, step) / step  # (B,N,res)
    oy = (torch.minimum(y2, hi) - torch.maximum(y1, lo)).clamp(0, step) / step
    occ = torch.zeros(B, n + 1, res, res, device=dev)
    if N > 0:
        cov = oy[..., :, None] * ox[..., None, :]  # (B,N,res,res)
        idx = cls.long().clamp(0, n)[..., None, None].expand(B, N, res, res)
        occ.scatter_reduce_(1, idx, cov, reduce="amax", include_self=True)
    occ = occ[:, :n]
    k = res // out
    return F.avg_pool2d(occ, k) if k > 1 else occ
