# Predictive feature caching for the Diffusion Twigs sampler — results
Run 546bc27c, 2026-12-01. QM9 (alpha, mu) Twigs checkpoint from run 52c9f810, 3x RTX 2080 Ti, 1000 reverse steps.

Training-free: no retraining, no change to the checkpoint. The equivariant block stack is skipped on
intervening solver steps and its outputs forecast from backward differences; the Twigs stem heads
(cls, cls2) and the prediction MLPs still run **every** step, so loop guidance always sees a fresh
property estimate computed from the forecast features.

## 1. The hook is numerically neutral
With the cache at interval 1 it never extrapolates, so it must not change anything.

| Comparison (32 molecules, 50 steps) | max abs diff |
|---|---|
| Two identical uncached runs (nondeterminism floor) | 0.01076 |
| Uncached vs cache at interval 1 | **0.00153** |

The cache deviates 7x *less* than two identical uncached runs differ from each other. PyG scatter
reductions are nondeterministic on CUDA, so exact reproducibility is unattainable; an earlier version
of this gate demanded it and produced a meaningless failure at 8.07e-03, below the true floor.

## 2. Newton backward differences beat the paper's published coefficients
Calibration, 64 molecules, interval 4, order 2. Lower MAE is better.

| Extrapolation scheme | MAE alpha | MAE mu |
|---|---|---|
| Newton backward differences (ours) | **1.651** | 0.670 |
| Paper Eq. 6, (+r)^i / i! D^i | 1.814 | 0.783 |
| Paper Eq. 6 as literally written, (-r)^i | 2.040 | 0.894 |

The published form treats i-th backward differences as i-th derivatives scaled by D^i, which is only
first-order accurate and is not exact for order >= 2; the Newton form is exact for polynomials up to
the cache order (verified in unit tests) and coincides with Eq. 6 at order 1. Only 64 samples, so
these are directional, but the ordering matches the mathematics.

## 3. Speed/quality frontier (confirmation, 1024 molecules)

| Config | Sampling (s) | Speedup | MAE alpha | MAE mu | Valid 3D |
|---|---|---|---|---|---|
| No cache (baseline) | 2783 | 1.00x | 1.609 | 0.679 | 96.6% |
| D=4, order 1 | 1682 | 1.65x | 1.647 | 0.699 | 96.8% |
| **D=5, order 1** | **1281** | **2.17x** | **1.662** | 0.711 | **96.5%** |
| D=8, order 2 | 1081 | 2.58x | 1.685 | 0.705 | 88.9% |

**D=5 order 1 is the usable operating point**: 2.17x faster with validity unchanged (96.5% vs 96.6%)
and MAE alpha 3.3% worse. D=8 order 2 is nominally fastest but 3D validity collapses by 7.7 points,
which the selection criterion missed because it budgeted only MAE alpha. Fix the picker to constrain
validity as well before reusing it.

Screening (256 molecules) agreed: order 1 dominated order 0 at every interval, and the frontier was
monotone in interval up to D=8.

## 4. What this says about the method
- Caching transfers to Twigs' **trunk + property-stem** sampler, where the trunk is cached while the
  stems run fresh every step. (Not a first for coupled branches in general: RA-CFGCache 2609.36433 and
  GuideCache 2611.25382 already handle cache error across CFG conditional/unconditional branches.
  The distinction here is that trunk and stems are structurally different sub-networks, not the same
  network evaluated twice.)
- **Loop guidance tolerates stale trunk features.** At D=5 only 20% of block evaluations run, yet
  property MAE degrades 3%. The trunk's feature trajectory is smooth over 5 solver steps.
- That smoothness is also evidence for the rectified-flow / MeanFlow direction: trajectories straight
  enough to extrapolate across 5 steps are plausible candidates for few-step distillation.
- Our 2.17x at matched validity is consistent with the paper's reported "twofold reduction in
  wall-clock inference time at matched sample quality".

## Caveats
- 1024 samples, one sampling seed. The paper protocol is 10,000.
- The teacher is our 15-hour JODO warm-start, not a fully trained Twigs model.
- Timings are from one node (gnode087) with 3 GPUs running configs concurrently; absolute seconds
  are not comparable to the parent run's single-GPU 954 s, but all comparisons here are internal.


## 5. Novelty, honestly assessed (added after a prior-art check)
Predictive feature caching for diffusion is a crowded, mature field.
- **Not new:** caching itself (TaylorSeer, FORA, TeaCache, ToCa); beating Taylor with a better
  interpolant (CH-Cache 2611.37217 Chebyshev-Hermite; Hybrid-Basis 2610.05254; Bezier 2610.16448;
  Koopman 2610.10366; DMD 2611.25689); caching across coupled branches (RA-CFGCache, GuideCache);
  caching for molecular geometry generation (Sommer et al. 2510.04646, the paper we implemented).
- **Ours, narrowly:** the Twigs trunk+stem setting; asymmetric caching where cached trunk features
  feed freshly computed stem heads; the measurement that loop guidance tolerates stale trunk
  features (20% of block evaluations, 3% property-error cost); and a correctness fix to the source
  paper's Eq. 6, which is not exact for order >= 2.
- **Assessment:** a paragraph in a Twigs-focused paper, not a standalone contribution. A standalone
  caching result would need something like a stem-disagreement-driven refresh schedule, and even that
  is close to "Disagree to Accelerate" (2608.01740).
