"""Predictive feature caching for the Twigs backbone (training-free inference acceleration).

Follows TaylorSeer-style predictive caching as described by Sommer et al., "Predictive Feature
Caching for Training-free Acceleration of Molecular Geometry Generation" (TMLR 2026,
arXiv:2510.04646): every `interval` solver steps the equivariant blocks run in full and the cache
stores the block outputs together with finite differences of order up to `order`; on the intervening
steps the block outputs are forecast by a local Taylor expansion and the blocks are skipped.

Only the equivariant block stack is skipped. The cheap prediction heads (node/edge MLPs) and the
Twigs stem heads (cls, cls2, cls3) always run on the forecast features, so loop guidance still sees
a fresh property estimate every step.

order=0 reduces to naive caching (reuse the last computed features).

Extrapolation scheme. We store backward differences over the caching interval D, so
Delta^1 F(k) = F(k) - F(k-D) and Delta^2 F(k) = F(k) - 2F(k-D) + F(k-2D). Writing s = r/D for a
forecast r solver steps past the last full compute, there are two ways to combine them:

* 'newton' (default): Newton's backward-difference interpolation,
  F(k+r) = sum_i  [prod_{j<i} (s + j) / i!]  Delta^i F(k).
  This is exact whenever the feature trajectory is a polynomial of degree <= order, which we verify
  in tests. At order 1 its coefficient is s, identical to the Taylor form below.
* 'taylor': the paper's Eq. 6, coefficient (sign*r)^i / (i! D^i) = (sign*s)^i / i!. This treats
  Delta^i as i-th derivatives scaled by D^i, which is only first-order accurate, so it is not exact
  for order >= 2. Kept so our runs can be compared against the published formulation.

`sign` only affects the 'taylor' scheme; the paper writes (-r)^i for its own difference convention,
and `calibrate()` measures both signs against true features rather than assuming one.
"""

import math

import torch

FEATURE_KEYS = ('h', 'edge_attr', 'pos', 'atom_hids', 'edge_hids')
SCHEMES = ('newton', 'taylor')


class TaylorFeatureCache:
    def __init__(self, interval=2, order=1, sign=1, scheme='newton'):
        if interval < 1:
            raise ValueError('interval must be >= 1')
        if order < 0:
            raise ValueError('order must be >= 0')
        if sign not in (1, -1):
            raise ValueError('sign must be +1 or -1')
        if scheme not in SCHEMES:
            raise ValueError(f'scheme must be one of {SCHEMES}')
        self.interval, self.order, self.sign, self.scheme = interval, order, sign, scheme
        self.reset()

    def coefficient(self, i, r):
        """Weight applied to the i-th backward difference when forecasting r steps ahead."""
        s = r / self.interval
        if self.scheme == 'taylor':
            return (self.sign * s) ** i / math.factorial(i)
        weight = 1.0
        for j in range(i):
            weight *= (s + j)
        return weight / math.factorial(i)

    def reset(self):
        self.diffs = []          # [F, dF, d2F, ...], each a dict of tensors
        self.step = 0            # solver-step index within this sampling run
        self.last_full = None    # step index of the most recent full compute
        self.full_computes = 0
        self.skipped = 0
        self.forecast_err = []   # populated only in calibration mode

    # --- scheduling -------------------------------------------------------
    def begin(self, step, is_last):
        """Called by the model before each forward. Returns True when blocks must run in full."""
        self.step = step
        # Always compute the first step (nothing to extrapolate from) and the last step, as the
        # paper does: "we guarantee, regardless of the caching interval D, that the last inference
        # step is computed via F".
        self.full = (step % self.interval == 0) or is_last or not self.diffs
        if self.full:
            self.full_computes += 1
        else:
            self.skipped += 1
        return self.full

    # --- cache update and forecast ---------------------------------------
    def store(self, feats):
        feats = {k: feats[k].detach() for k in FEATURE_KEYS}
        new = [feats]
        for i in range(1, self.order + 1):
            if len(self.diffs) < i:
                break
            new.append({k: new[i - 1][k] - self.diffs[i - 1][k] for k in FEATURE_KEYS})
        self.diffs = new
        self.last_full = self.step

    def predict(self):
        if not self.diffs:
            raise RuntimeError('cache is empty; a full compute must happen first')
        r = self.step - self.last_full
        out = {k: v.clone() for k, v in self.diffs[0].items()}
        for i in range(1, len(self.diffs)):
            coef = self.coefficient(i, r)
            for k in out:
                out[k] = out[k] + coef * self.diffs[i][k]
        return out

    # --- diagnostics ------------------------------------------------------
    def record_forecast_error(self, true_feats):
        """Compare what we would have forecast against the true features (calibration only)."""
        if not self.diffs or self.last_full == self.step:
            return
        pred = self.predict()
        for k in FEATURE_KEYS:
            a, b = pred[k].float(), true_feats[k].float()
            self.forecast_err.append((k, (a - b).norm().item() / (b.norm().item() + 1e-12)))

    def summary(self):
        total = self.full_computes + self.skipped
        return {'interval': self.interval, 'order': self.order, 'sign': self.sign,
                'scheme': self.scheme,
                'full_computes': self.full_computes, 'skipped': self.skipped,
                'block_eval_fraction': self.full_computes / max(total, 1)}


@torch.no_grad()
def calibrate(model, sampler_inputs, steps=40, interval=4, max_order=2):
    """Run a short full-precision sampling trace and report relative forecast error per order/sign.

    Returns {(order, sign): mean relative error}. Used to pick the sign convention empirically
    rather than guessing it from the paper's notation.
    """
    results = {}
    for order in range(1, max_order + 1):
        for sign in (1, -1):
            cache = TaylorFeatureCache(interval=interval, order=order, sign=sign)
            cache.calibration = True
            model._feature_cache = cache
            sampler_inputs(model, steps)
            errs = [e for _, e in cache.forecast_err]
            results[(order, sign)] = sum(errs) / max(len(errs), 1)
    model._feature_cache = None
    return results
