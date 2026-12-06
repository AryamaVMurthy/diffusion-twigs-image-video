# Diffusion Twigs: from molecules to images and video

**Anivarth Varma · Aryama V Murthy**

[Diffusion Twigs](https://arxiv.org/abs/2410.24012) (Mercatali et al., NeurIPS 2024) pairs a **trunk** diffusion model, which generates an object, with small **stems** that predict its properties and feed them back into the trunk while it samples. This repository reproduces Diffusion Twigs on molecules, makes its sampler 2× faster, and carries the idea to large image and video generators, where it becomes **SPROUT**: diffusion models that prompt themselves with twigs grown on their own features.

![Diffusion Twigs](assets/twigs_architecture.png)

🖥️ [Presentation (PDF)](presentation/twigs_talk.pdf) · 🤗 Weights: [`Anivarth/Diffusion_twigs`](https://huggingface.co/Anivarth/Diffusion_twigs) (QM9) · [`Aryama/diffusion-twigs-image-video`](https://huggingface.co/Aryama/diffusion-twigs-image-video) (Sana, Wan) · [`Anivarth/diffusion-twigs-pixeldit`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit) (PixelDiT)

## The work, in order

| # | Section | What it is | Headline result |
|---|---|---|---|
| 1 | [Reproduction](1_reproduction/) | Diffusion Twigs on QM9 (α, μ), warm-started from JODO | μ MAE 0.683 (paper 0.712) in 15 GPU-hours |
| 2 | [Feature caching](2_feature_caching/) | Training-free predictive caching of the trunk's features | **2.17× faster** sampling, validity unchanged |
| 3 | [Conditional generation](3_conditional_generation/) | Twigs on a frozen Sana generator with segmentation / depth / box / caption inputs | layout match **+37%**, hallucination −6.6 pts |
| 4 | [SPROUT on images](4_sprout_images/) | The presence twig writes the objects it sees into the prompt | KID **−31%** (Sana), **−33%** (PixelDiT); stacks with PAG |
| 5 | [SPROUT-R on video](5_sprout_video/) | Read a silhouette twig after one step, then restart the editor | better object placement on unseen DAVIS videos |

Each section folder has its own README with the description, diagrams, results, models and a map of the code it uses.

## 1 · Reproduction

We reproduce Diffusion Twigs on QM9 conditioned on polarizability α and dipole moment μ, starting from the JODO checkpoint (15 h, 4× RTX 2080 Ti): MAE α 1.576 and μ **0.683**, against the paper's 1.46 and 0.712, with 96.5% valid molecules. → [1_reproduction](1_reproduction/)

## 2 · Predictive feature caching

The trunk's features change smoothly between sampling steps, so we compute them every *D* steps and forecast them in between (Newton backward differences), while the stems run every step. At D = 5 sampling is 2.17× faster with validity unchanged. → [2_feature_caching](2_feature_caching/)

![Caching](assets/caching_overview.png)

## 3 · Conditional generation

Twigs grown on a frozen Sana-0.6B follow a given layout. Encoding the maps sharply and writing the map's objects into the prompt raises layout match by 37% and box recall by 36% over the baseline. → [3_conditional_generation](3_conditional_generation/)

![Conditional generation](assets/conditional_pipeline.png)

## 4 · SPROUT: models that prompt themselves

With no conditions, a presence twig reads the generator mid-sampling and its object list becomes the prompt. On two very different generators (latent Sana, pixel-space PixelDiT) KID falls by 31% and 33%, and combined with PAG it gives the best results of all methods tested. → [4_sprout_images](4_sprout_images/)

![SPROUT](assets/sprout.png)

## 5 · SPROUT-R: video editing

A video editor commits to moving an object within its first steps, so a silhouette twig reads one step of a first pass and the editor restarts from the same noise with the twig's mask. Placement improves on YouTube-VOS and unseen DAVIS videos, and the twig can also pick the best of four starting noises. → [5_sprout_video](5_sprout_video/)

![SPROUT-R](assets/sprout_r.png)

## Trained models

All weights are public. Base models (Sana-0.6B, PixelDiT-1.3B, Wan 2.1 VACE-1.3B, JODO) download from their own repos; we release only what we trained.

| Section | Model | Hugging Face |
|---|---|---|
| 1, 2 | QM9 Twigs (α, μ), warm-started from JODO | [`Anivarth/Diffusion_twigs`](https://huggingface.co/Anivarth/Diffusion_twigs) |
| 3 | Sana conditional model | [`image/H6_sana_lora.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/H6_sana_lora.safetensors) |
| 4 | Sana LoRA + twigs | [`image/TB_sana_lora_twigs.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/TB_sana_lora_twigs.safetensors) |
| 4 | Sana presence twig | [`image/presence_twig.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/presence_twig.safetensors) |
| 4 | PixelDiT LoRA | [`pixeldit_lora.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/pixeldit_lora.safetensors) |
| 4 | PixelDiT twigs (segmentation, depth, presence) | [`pixeldit_twigs.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/pixeldit_twigs.safetensors) |
| 4 · ablation | Residual adapter: twig layout fed back through the token stream instead of the prompt | [`ablations/pixeldit_residual_adapter.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/ablations/pixeldit_residual_adapter.safetensors) |
| 4 · ablation | Longer (15k-step) separately trained PixelDiT presence twig | [`ablations/pixeldit_long_presence_twig.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/ablations/pixeldit_long_presence_twig.safetensors) |
| 4 · ablation | Presence twig on a frozen PixelDiT at 1024 px, no adapter | [`ablations/pixeldit1024_frozen_presence_twig.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/ablations/pixeldit1024_frozen_presence_twig.safetensors) |
| 5 | Wan W1 next-frame editor | [`video/W1_wan_vace_lora.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/video/W1_wan_vace_lora.safetensors) |
| 5 | Wan silhouette twig | [`video/VT_silhouette_twig.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/video/VT_silhouette_twig.safetensors) |

`python scripts/checkpoints.py fetch RUNS` downloads the Sana and Wan weights into the layout `twigs.cli` expects.

## Directory structure

```
.
├── README.md
├── 1_reproduction/                 QM9 Diffusion Twigs reproduction
│   ├── README.md
│   ├── run.sh                      train from JODO, sample, evaluate
│   └── Diffusion_twigs/            Twigs source (vendored, with fixes)
│       ├── reproduce.py            CLI: qm9-train / qm9-sample
│       ├── repro/                  reproduction harness (training, sampling, metrics, JODO warm start, caching)
│       ├── models/                 equivariant graph transformer (trunk) and stem heads
│       ├── configs/, datasets/, evaluation/, diffusion/, cond_gen/
│       ├── losses.py, sampling.py, run_lib.py, main.py
│       └── tests/                  unit tests (including the cache)
├── 2_feature_caching/              predictive feature caching
│   ├── README.md
│   ├── cache_sweep.sh              neutrality check, calibration, speed/quality sweep
│   └── results/                    sweep configurations and neutrality measurement
├── 3_conditional_generation/       twigs on Sana with layout inputs
│   ├── README.md
│   └── results/                    test-split comparisons, example sheets, first-stage runs
├── 4_sprout_images/                SPROUT on Sana and PixelDiT
│   ├── README.md
│   └── results/
│       ├── sana/                   Sana sheets, KID and per-image scores
│       └── pixeldit/               PixelDiT summaries and per-image scores (SPROUT, PAG/SEG, captions, multi-twig)
├── 5_sprout_video/                 SPROUT-R video editing
│   ├── README.md
│   └── results/
│       ├── twig_restart/           per-edit scores and twig logs for each restart variant, example sheets
│       ├── editor_v2/              editor training and evaluation scores
│       └── seed_search_scores.csv
├── twigs/                          shared image + video library (sections 3–5)
│   ├── cli.py                      single entry point: python -m twigs.cli ...
│   ├── model/                      Sana trunk, twig heads, condition encoders, presence twig
│   ├── sample/                     samplers and the self-prompting loop (loop.py)
│   ├── train/                      LoRA training loop and losses
│   ├── data/                       COCO preprocessing, condition rendering, class-list prompts
│   ├── eval/                       metrics, paired bootstrap, KID, VLM judge
│   ├── edit/                       frame-pair mining, edit evaluation, twig restart, seed search
│   └── wan/                        Wan 2.1 VACE editor and silhouette twig
├── configs/                        training configs (A, H6, TB, ...) and evaluation specs (configs/eval/)
├── scripts/
│   ├── ada/                        PixelDiT pipelines: generation, SPROUT / PAG / SEG, scoring, twig training
│   ├── modal/                      PixelDiT training and video seed-search jobs
│   ├── turing/                     Slurm wrappers and environment setup
│   ├── theory/                     toy models behind the analysis
│   ├── checkpoints.py              fetch / export Hugging Face weights
│   └── analyze_*.py, gated_policy.py, ...   analysis scripts
├── tests/                          unit tests for the image + video library
├── theory/                         theory notes and toy-model figures
├── report/                         project report
├── presentation/                   slides (LaTeX, PDF, figures)
├── assets/                         diagrams used in the READMEs
├── extras/lora_twigs/              Twigs for LoRA weight generation
├── modal_app.py                    Modal entry points
└── requirements.txt
```

## Setup

```bash
# image + video (sections 3–5): Python 3.12, one 48 GB GPU per job
pip install "torch==2.14.1" torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest tests -q

# molecules (sections 1–2)
conda env create -f 1_reproduction/Diffusion_twigs/env.yml
bash 1_reproduction/run.sh
```

Data: QM9 (sections 1–2), COCO 2017 (3–4), YouTube-VOS 2019 and DAVIS 2017 (5). `scripts/turing/setup.sh` lists every pretrained model used (Sana, PixelDiT, Wan 2.1 VACE, Mask2Former, Depth Anything V2, CLIP, DINOv2, Qwen2.5-VL).

## Credits

Diffusion Twigs: Mercatali et al., NeurIPS 2024 ([paper](https://arxiv.org/abs/2410.24012), [code](https://github.com/Aalto-QuML/Diffusion_twigs)). JODO, [Sana](https://github.com/NVlabs/Sana), [PixelDiT](https://github.com/NVlabs/PixelDiT), [Wan 2.1 / VACE](https://github.com/Wan-Video/Wan2.1), Mask2Former, Depth Anything V2, DINOv2, Qwen2.5-VL. Data: QM9, COCO, YouTube-VOS, DAVIS.
