# 1 · Reproducing Diffusion Twigs on QM9

[Diffusion Twigs](https://arxiv.org/abs/2410.24012) (Mercatali et al., NeurIPS 2024) generates an object with a **trunk** diffusion process and its properties with small **stem** processes that run alongside. At every sampling step the stems' property estimate is fed back into the trunk (**loop guidance**).

![Diffusion Twigs architecture](../assets/twigs_architecture.png)

![The maths in four lines](../assets/twigs_maths.png)

## What we ran

We reproduced the QM9 experiment conditioned on two properties, polarizability α and dipole moment μ, warm-started from the published [JODO](https://github.com/GRAPH-0/JODO) checkpoint (same trunk, no stems).

| | Paper | Ours |
|---|---|---|
| Start | from scratch | JODO weights |
| Training | long schedule | 15 h on 4× RTX 2080 Ti, 116,845 updates (batch 128) |
| Sampler | 1000 steps | 1000 steps |
| Evaluation | 10,000 molecules | 256 molecules |

## Results

![Reproduction results](../assets/reproduction_results.png)

| Property MAE ↓ | Ours | Twigs (paper) | JODO (paper) |
|---|---|---|---|
| α (bohr³) | 1.576 | 1.46 | 1.52 |
| μ (D) | **0.683** | 0.712 | 0.717 |

Validity 96.5% (3D) / 96.9% (2D), molecule stability 91.8% / 96.5%, FCD 2.29 (3D) / 1.54 (2D), uniqueness 100%, novelty 72.6%.

**Fixes to the released code.** Our harness corrects bugs in the public Twigs code: a broadcasting error that compares every property prediction with every target in the batch, a third-property target read as `context[1,2]` instead of `context[:,2]`, an auxiliary loss that scales with batch size, and a discrete noise schedule that tests an undefined variable. The released behaviour stays available as the `official-fixed` variant next to the paper's specified `twigs-sde`.

## Model

| Model | Hugging Face |
|---|---|
| QM9 Twigs (α, μ), warm-started from JODO | [`Anivarth/Diffusion_twigs`](https://huggingface.co/Anivarth/Diffusion_twigs) |

## Where the code is

```
1_reproduction/
  run.sh                      training + sampling entry point (15 h budget, 4 GPUs)
  Diffusion_twigs/            Twigs source (vendored upstream, with our fixes)
    reproduce.py              CLI: qm9-train / qm9-sample
    repro/                    our reproduction harness
      cli.py                  training, sampling and evaluation commands
      jodo_init.py            warm start from the JODO checkpoint, with a trunk-parity check
      qm9.py, molecular_metrics.py   data and metrics (MAE, validity, stability, FCD)
      distributed.py          multi-GPU training
      caching.py              predictive feature cache (see ../2_feature_caching)
    models/                   equivariant graph transformer (trunk) and stem heads
    losses.py, sampling.py    training objective and samplers
    tests/                    unit tests
```

```bash
bash 1_reproduction/run.sh      # trains from the JODO checkpoint, then samples and evaluates
```
