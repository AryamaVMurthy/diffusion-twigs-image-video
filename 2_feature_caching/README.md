# 2 · Predictive feature caching: 2.17× faster Twigs sampling

Sampling a molecule takes 1000 steps, and at every step the expensive trunk network runs again. Between neighbouring steps the molecule changes very little, so the trunk's internal **features** follow a smooth path. We run the trunk only every *D* steps and **forecast** its features in between. The cheap stem heads still run at every step on the forecast features, so loop guidance always sees a fresh property estimate. No retraining: the same checkpoint, a faster sampler.

![Caching overview](../assets/caching_overview.png)

## The forecast

With `F_t` the features at the latest computed step and `F_{t-D}` those from the computed step before, the order-1 forecast *k* steps ahead is a straight line:

```
F̂_{t+k} = F_t + (k/D) · (F_t − F_{t−D})
```

For order *m* we use Newton's backward-difference form, which is exact for curves of degree *m*:

```
F̂_{t+k} = Σ_{i=0..m}  C(k/D + i − 1, i) · ∇^i F_t ,      ∇F_t = F_t − F_{t−D}
```

The Taylor form in the source paper treats `∇^i F / D^i` as the *i*-th derivative, which is only first-order accurate.

![Forecast](../assets/caching_forecast.png)

| Forecast rule (D = 4, order 2) | MAE α ↓ | MAE μ ↓ |
|---|---|---|
| Taylor form, as published | 2.040 | 0.894 |
| Taylor form, sign corrected | 1.814 | 0.783 |
| **Newton form (ours)** | **1.651** | **0.670** |

## Results (1024 molecules, 1000 steps)

![Caching results](../assets/caching_results.png)

| Config | Time (s) | Speed-up | MAE α | MAE μ | Valid 3D |
|---|---|---|---|---|---|
| No cache | 2783 | 1.00× | 1.609 | 0.679 | 96.6% |
| D = 4, order 1 | 1682 | 1.65× | 1.647 | 0.699 | 96.8% |
| **D = 5, order 1** | **1281** | **2.17×** | 1.662 | 0.711 | **96.5%** |
| D = 8, order 2 | 1081 | 2.58× | 1.685 | 0.705 | 88.9% |

At D = 5 the trunk runs on 20% of the steps, sampling is 2.17× faster and validity is unchanged. With the cache at interval 1 (never forecasting), outputs differ from uncached sampling by 0.0015, below the 0.0108 run-to-run difference of two identical uncached runs, so the hook itself is numerically neutral.

## Model

Caching is training-free; it accelerates the QM9 Twigs checkpoint from section 1: [`Anivarth/Diffusion_twigs`](https://huggingface.co/Anivarth/Diffusion_twigs).

## Where the code is

```
2_feature_caching/
  cache_sweep.sh              neutrality check, forecast calibration, speed/quality sweep
  results/configs.csv         all 20 configurations (16 screening at 256 molecules, 4 confirmation at 1024)
  results/exactness.json      neutrality measurement
1_reproduction/Diffusion_twigs/
  repro/caching.py            the cache: trunk skipped on intermediate steps, Newton forecast, stems fresh
  repro/cache_report.py       sweep aggregation and configuration selection
  tests/test_caching.py       exactness on polynomials, skip fractions
```

```bash
bash 2_feature_caching/cache_sweep.sh
```

`cache_sweep.sh` switches into `1_reproduction/` and runs the code in `Diffusion_twigs/` there.
