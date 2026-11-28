"""Metric primitives (plan §7.4). Pure torch/numpy so they are unit-testable on CPU."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from twigs.constants import N_SEG, VOID


def seg_inter_union(pred: torch.Tensor, gt: torch.Tensor, keep: torch.Tensor, n: int = N_SEG):
    """pred, gt: (H,W) long class maps (gt may contain VOID); keep: (H,W) bool. Returns inter[n], union[n] (long)."""
    m = keep & (gt != VOID) & (pred >= 0) & (pred < n)
    p, g = pred[m].long(), gt[m].long()
    conf = torch.bincount(g * n + p, minlength=n * n).view(n, n)
    inter = conf.diag()
    union = conf.sum(0) + conf.sum(1) - inter
    return inter, union


def miou(inter: np.ndarray, union: np.ndarray):
    """inter/union summed over images: (n,). Mean IoU over classes with union > 0."""
    ok = union > 0
    return float((inter[ok] / union[ok]).mean()) if ok.any() else float("nan")


def box_iou(a: torch.Tensor, b: torch.Tensor):
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros(a.shape[0], b.shape[0])
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter).clamp_min(1e-9)


def match_boxes(pred_b, pred_c, gt_b, gt_c, thr=0.5):
    """Class-aware one-to-one Hungarian matching. Returns (n_gt, n_matched, sum_iou_matched)."""
    n_match, s_iou = 0, 0.0
    for c in gt_c.unique().tolist():
        g = gt_b[gt_c == c]
        p = pred_b[pred_c == c]
        if len(p) == 0:
            continue
        iou = box_iou(g, p).numpy()
        r, k = linear_sum_assignment(-iou)
        ok = iou[r, k] >= thr
        n_match += int(ok.sum())
        s_iou += float(iou[r, k][ok].sum())
    return int(len(gt_b)), n_match, s_iou


def ap50(dets, gts, n_cls):
    """dets: list over images of (boxes[N,4], scores[N], labels[N]); gts: list of (boxes[M,4], labels[M]).
    COCO-style 101-point interpolated AP at IoU 0.5, mean over classes with GT."""
    aps = []
    for c in range(n_cls):
        recs, n_gt = [], 0
        for (db, ds, dl), (gb, gl) in zip(dets, gts):
            g = gb[gl == c]
            n_gt += len(g)
            d, s = db[dl == c], ds[dl == c]
            if len(d) == 0:
                continue
            order = torch.argsort(s, descending=True)
            d, s = d[order], s[order]
            used = torch.zeros(len(g), dtype=torch.bool)
            iou = box_iou(d, g)
            for i in range(len(d)):
                tp = 0
                if len(g):
                    cand = iou[i].clone()
                    cand[used] = -1
                    j = int(cand.argmax())
                    if cand[j] >= 0.5:
                        used[j] = True
                        tp = 1
                recs.append((float(s[i]), tp))
        if n_gt == 0:
            continue
        if not recs:
            aps.append(0.0)
            continue
        recs.sort(key=lambda x: -x[0])
        tp = np.cumsum([r[1] for r in recs])
        fp = np.cumsum([1 - r[1] for r in recs])
        rec = tp / n_gt
        prec = tp / np.maximum(tp + fp, 1e-9)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        ap = 0.0
        for rt in np.linspace(0, 1, 101):
            k = np.searchsorted(rec, rt, side="left")
            ap += prec[k] if k < len(prec) else 0.0
        aps.append(ap / 101)
    return float(np.mean(aps)) if aps else float("nan")


def _rank(x):
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(len(x), dtype=x.dtype, device=x.device)
    return r


def spearman(a: torch.Tensor, b: torch.Tensor):
    if a.numel() < 3:
        return float("nan")
    ra, rb = _rank(a.double()), _rank(b.double())
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


def depth_align(pred: torch.Tensor, ref: torch.Tensor, keep: torch.Tensor, n_sample=16384, seed=0):
    """pred, ref: (H,W) float; keep bool. Fit ref ≈ a*pred + b (a >= 0); return rmse, spearman."""
    p, r = pred[keep].double(), ref[keep].double()
    if p.numel() < 3:
        return float("nan"), float("nan")
    pc = p - p.mean()
    a = float((pc * (r - r.mean())).sum() / (pc * pc).sum().clamp_min(1e-12))
    if a <= 0:
        a, b = 0.0, float(r.mean())
    else:
        b = float(r.mean() - a * p.mean())
    rmse = float(((a * p + b - r) ** 2).mean().sqrt())
    if p.numel() > n_sample:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(p.numel(), generator=g)[:n_sample]
        p, r = p.cpu()[idx], r.cpu()[idx]
    return rmse, spearman(p, r)


def kid(f_gen: np.ndarray, f_real: np.ndarray, subsets=100, subset_size=1000, seed=0):
    """Unbiased MMD^2 with cubic polynomial kernel (as torch-fidelity), mean over random subsets."""
    rng = np.random.default_rng(seed)
    m = min(subset_size, len(f_gen), len(f_real))
    d = f_gen.shape[1]
    vals = []
    for _ in range(subsets):
        x = f_gen[rng.choice(len(f_gen), m, replace=False)].astype(np.float64)
        y = f_real[rng.choice(len(f_real), m, replace=False)].astype(np.float64)
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))
