"""Correctness tests for predictive feature caching (repro/caching.py)."""

import torch

from repro.caching import TaylorFeatureCache, FEATURE_KEYS


def _feats(scale):
    return {k: torch.full((2, 3), float(scale)) for k in FEATURE_KEYS}


def test_interval_one_always_computes():
    cache = TaylorFeatureCache(interval=1, order=1)
    for step in range(5):
        assert cache.begin(step, is_last=step == 4) is True
        cache.store(_feats(step))
    assert cache.skipped == 0
    assert cache.summary()['block_eval_fraction'] == 1.0


def test_first_and_last_steps_are_always_full():
    cache = TaylorFeatureCache(interval=4, order=1)
    full = []
    for step in range(8):
        full.append(cache.begin(step, is_last=step == 7))
        if full[-1]:
            cache.store(_feats(step))
    assert full[0] is True and full[-1] is True


def test_order_zero_is_naive_reuse():
    cache = TaylorFeatureCache(interval=3, order=0)
    cache.begin(0, False); cache.store(_feats(10))
    cache.begin(1, False)
    assert torch.allclose(cache.predict()['h'], torch.full((2, 3), 10.0))


def test_order_two_extrapolates_a_quadratic_exactly():
    """Newton backward differences are exact for polynomials up to the cache order."""
    D = 3
    cache = TaylorFeatureCache(interval=D, order=2, scheme='newton')
    for k in (0, D, 2 * D):
        cache.begin(k, False); cache.store(_feats(k * k))
    for r in range(1, D):
        cache.begin(2 * D + r, False)
        assert abs(float(cache.predict()['h'][0, 0]) - (2 * D + r) ** 2) < 1e-6


def test_paper_taylor_coefficients_are_not_exact_for_order_two():
    """The published Eq. 6 treats differences as scaled derivatives; kept for comparison only."""
    D = 3
    cache = TaylorFeatureCache(interval=D, order=2, scheme='taylor')
    for k in (0, D, 2 * D):
        cache.begin(k, False); cache.store(_feats(k * k))
    cache.begin(2 * D + 1, False)
    assert abs(float(cache.predict()['h'][0, 0]) - (2 * D + 1) ** 2) > 1e-6


def test_order_one_extrapolates_a_linear_trajectory_exactly():
    """Features moving at a constant rate must be forecast exactly by a first-order expansion."""
    D = 4
    cache = TaylorFeatureCache(interval=D, order=1)
    # A linear trajectory: value == step. Two full computes D apart establish the slope.
    cache.begin(0, False); cache.store(_feats(0))
    cache.begin(D, False); cache.store(_feats(D))
    for r in range(1, D):
        cache.begin(D + r, False)
        got = cache.predict()['h']
        assert torch.allclose(got, torch.full((2, 3), float(D + r)), atol=1e-5), (r, got[0, 0])


def test_skip_fraction_matches_interval():
    D, steps = 5, 100
    cache = TaylorFeatureCache(interval=D, order=1)
    for step in range(steps):
        if cache.begin(step, is_last=step == steps - 1):
            cache.store(_feats(step))
    # one full compute per interval, plus the forced final step
    assert cache.full_computes <= steps // D + 2
    assert cache.summary()['block_eval_fraction'] < 1.5 / D


def test_reset_clears_state():
    cache = TaylorFeatureCache(interval=2, order=1)
    cache.begin(0, False); cache.store(_feats(1))
    cache.reset()
    assert cache.diffs == [] and cache.full_computes == 0
    assert cache.begin(0, False) is True
