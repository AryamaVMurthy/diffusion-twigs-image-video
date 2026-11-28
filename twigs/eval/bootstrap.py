"""Paired bootstrap over image IDs (plan §7.5). Vectorised: all resamples are drawn as one (B, n) index matrix."""
import numpy as np


def _mean_vec(x, idx):
    v = x[idx]                                   # (B, n) or (n,)
    with np.errstate(all="ignore"):
        return np.nanmean(v, axis=-1)


def _ratio_vec(pair, idx):
    num, den = pair
    d = den[idx].sum(-1)
    with np.errstate(all="ignore"):
        return np.where(d > 0, num[idx].sum(-1) / np.where(d > 0, d, 1), np.nan)


def _miou_vec(pair, idx):
    inter, union = pair
    i, u = inter[idx].sum(-2), union[idx].sum(-2)        # (..., K)
    ok = u > 0
    with np.errstate(all="ignore"):
        r = np.where(ok, i / np.where(ok, u, 1), np.nan)
        return np.nanmean(r, axis=-1)


def mean_stat(x, idx):
    return float(_mean_vec(x, idx))


def ratio_stat(pair, idx):
    return float(_ratio_vec(pair, idx))


def miou_stat(pair, idx):
    return float(_miou_vec(pair, idx))


_VEC = {mean_stat: _mean_vec, ratio_stat: _ratio_vec, miou_stat: _miou_vec}


def paired_bootstrap(stat_fn, data_a, data_b=None, n_ids=None, B=2000, seed=0, alpha=0.05, chunk=250):
    """Returns (point, lo, hi) for stat(a), or stat(a) - stat(b) on the same resampled image IDs."""
    vec = _VEC[stat_fn]
    n = n_ids
    full = np.arange(n)
    f = (lambda idx: vec(data_a, idx) - vec(data_b, idx)) if data_b is not None else (lambda idx: vec(data_a, idx))
    point = float(f(full))
    rng = np.random.default_rng(seed)
    bs = np.concatenate([np.atleast_1d(f(rng.integers(0, n, (min(chunk, B - s), n)))) for s in range(0, B, chunk)])
    bs = bs[np.isfinite(bs)]
    if len(bs) == 0:
        return point, float("nan"), float("nan")
    qlo, qhi = float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))
    if stat_fn is miou_stat and data_b is None:
        # Pooled per-class IoU is strongly biased under resampling with replacement (the whole bootstrap
        # distribution can sit below the point estimate). For absolute values use a normal interval from
        # the bootstrap SE (spread only); paired differences keep the percentile interval (bias cancels).
        se = float(np.std(bs, ddof=1))
        return point, point - 1.96 * se, point + 1.96 * se
    return point, qlo, qhi
