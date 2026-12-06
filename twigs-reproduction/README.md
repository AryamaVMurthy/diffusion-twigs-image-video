# Diffusion Twigs on molecules: QM9 reproduction, inference acceleration, and LoRA weight programming

This directory holds the molecular-graph side of the project, separate from the image/video work in
the repository root. It covers three things:

1. **A reproduction of [Diffusion Twigs](https://arxiv.org/abs/2410.24012)** (Mercatali, Verma, Freitas,
   Garg; NeurIPS 2024) on QM9 conditioned on polarizability α and dipole moment μ, warm-started from
   the published [JODO](https://github.com/GRAPH-0/JODO) checkpoint.
2. **Predictive feature caching** for the Twigs sampler: a training-free 2.17× inference speedup at
   matched molecule validity, plus a correction to the source paper's extrapolation formula.
3. **LoRA weight programming** pilots: using Twigs to generate LoRA adapters for Qwen3.5-2B
   conditioned on measured properties of the adapter. Negative result, documented below.

## Trained weights

| Model | Hugging Face | Size | What it is |
|---|---|---|---|
| QM9 Twigs (α, μ), warm-started from JODO | [`Anivarth/Diffusion_twigs`](https://huggingface.co/Anivarth/Diffusion_twigs) | 689 MB | Public. `last.pt` holds model + EMA weights + optimizer + RNG state; evaluation used the EMA weights. The repo also carries `config.json`, `provenance.json` (SHA-256 of every source file), the evaluation output and the generated molecules as SDF. |

The LoRA generator checkpoints from experiment 3 are **not** published: they live on the ADA cluster
under `~/lora_twigs_cache/`, and the result they produced was negative, so they have little reuse
value. See "Status" at the end.

## Results

### QM9 conditional generation (256 samples, one seed)

| Property MAE ↓ | This model | Twigs, paper Table 5 (10k samples) | JODO, paper Table 5 |
|---|---|---|---|
| α (bohr³) | 1.576 | 1.46 | 1.52 |
| μ (D) | **0.683** | 0.712 | 0.717 |

Validity 96.5% (3D) / 96.9% (2D), molecule stability 91.8% / 96.5%, FCD 2.29 (3D) / 1.54 (2D),
uniqueness 100%, novelty 72.6%. Trained for 15 h on 4× RTX 2080 Ti (116,845 updates) rather than the
paper's 3,000,000 from-scratch updates. **No same-conditions JODO baseline was run**, so this does
not demonstrate that Twigs beats JODO; the JODO column is the paper's own number.

### Predictive feature caching (1024 samples)

| Config | Speedup | MAE α | MAE μ | Valid 3D |
|---|---|---|---|---|
| No cache | 1.00× | 1.609 | 0.679 | 96.6% |
| D=4, order 1 | 1.65× | 1.647 | 0.699 | 96.8% |
| **D=5, order 1** | **2.17×** | 1.662 | 0.711 | **96.5%** |
| D=8, order 2 | 2.58× | 1.685 | 0.705 | 88.9% |

D=5 order 1 is the usable operating point: validity unchanged, property error 3.3% worse. D=8 is
faster but loses 7.7 points of validity.

Raw per-configuration data for all 20 runs (16 screening at 256 samples, 4 confirmation at 1024) is
in [`reports/caching-sweep/configs.csv`](reports/caching-sweep/configs.csv), and the neutrality
measurement in [`reports/caching-sweep/exactness.json`](reports/caching-sweep/exactness.json).
Caching is training-free, so it produces no weights of its own: it accelerates the same
`Anivarth/Diffusion_twigs` checkpoint listed above.

Two supporting findings:

- **The hook is numerically neutral.** With the cache at interval 1 (never extrapolating), sampling
  deviates 0.0015 from uncached, while two *identical* uncached runs differ by 0.0108 — PyG scatter
  reductions are nondeterministic on CUDA and 1000 reverse steps amplify that chaotically.
- **The source paper's Eq. 6 is not exact for order ≥ 2.** It treats i-th backward differences as
  i-th derivatives scaled by Dⁱ, which is only first-order accurate. Newton's backward-difference
  form is exact for polynomials up to the cache order and coincides with Eq. 6 at order 1. Measured
  at interval 4, order 2 (64 samples): Newton MAE α **1.651**, Eq. 6 with (+r)ⁱ **1.814**, Eq. 6 as
  literally written with (−r)ⁱ **2.040**.

Predictive caching for diffusion is a mature field (TaylorSeer, FORA, TeaCache, ToCa; better bases in
CH-Cache, Hybrid-Basis, Bézier, Koopman; coupled-branch caching in RA-CFGCache and GuideCache; and
molecular geometry caching in [arXiv:2510.04646](https://arxiv.org/abs/2510.04646), the method we
implemented). What is specific here is the Twigs trunk+stem setting, the asymmetric arrangement where
cached trunk features feed freshly computed stem heads every step, and the measurement that loop
guidance tolerates stale trunk features.

### LoRA weight programming (negative result)

Generating rank-4 LoRA adapters for Qwen3.5-2B conditioned on a measured sentiment score. A zoo of
640 real adapters was trained, then Twigs and classifier-free-guidance generators were trained on
their weights. Generated adapters preserved the language model (WikiText loss 2.86 vs 2.78 base,
after adding clamping; 14.8 before) but **did not reliably control sentiment**: rank correlation
between requested and achieved sentiment was negative in most settings. Retrieving the nearest
existing adapter from the zoo beat generation by roughly 11× on sentiment error. Full write-up in
[`reports/lit_review_weight_programming.md`](reports/lit_review_weight_programming.md).

## Layout

```
qm9_twigs/
  Diffusion_twigs/            vendored upstream source with fixes (see repro/)
    repro/                    our reproduction harness: training, sampling, evaluation
      caching.py              predictive feature cache (Newton backward differences)
      jodo_init.py            warm start from the published JODO checkpoint, with trunk-parity check
      cache_report.py         sweep aggregation and configuration selection
    tests/test_caching.py     cache arithmetic: exactness on polynomials, skip fractions
  run.sh                      training entry point (15 h budget, 4 GPUs)
  cache_sweep.sh              caching correctness + calibration + speed/quality sweep
  upload_hf.sh                publishes the checkpoint to Hugging Face
lora_twigs/                   LoRA weight-programming pilots
reports/                      literature review, improvement directions, caching results
twigs-jodo-reproduction-audit.md   audit of the released Twigs code against the paper
```

## Upstream defects found

The audit (`twigs-jodo-reproduction-audit.md`) documents 13 defects in the released Twigs code,
including a broadcasting bug that compares every property prediction against every target in the
batch, a third-property target read as `context[1,2]` instead of `context[:,2]`, an auxiliary loss
that scales with batch size, and a discrete noise schedule that tests an undefined variable. Our
`repro/` harness fixes these and keeps the released behaviour available as a named variant
(`official-fixed`) alongside the paper's specified one (`twigs-sde`).

## Status

- QM9 reproduction and caching: complete, weights public.
- LoRA weight programming: negative result, checkpoints retained on ADA only.
- Not done: a same-conditions JODO baseline; the 10,000-sample paper protocol; the target-shortcut
  ablation that the audit flagged as unmeasured (D2).
