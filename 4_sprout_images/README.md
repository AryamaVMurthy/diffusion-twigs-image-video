# 4 · SPROUT: diffusion models that prompt themselves (Sana, PixelDiT)

**SPROUT** (Self-PROmpting thrOUgh Twigs) generates images with **no conditions at all**. A small **presence twig** reads the generator's internal features partway through sampling and predicts which of the 133 COCO object classes the image is turning into. That object list becomes the prompt for the remaining steps, so the generator commits to what it has already started to draw.

## Why the prompt

Feeding the twig's prediction back into the generator's internal features (the original Twigs loop), as a layout input, or through a residual adapter leaves the image unchanged, even with the true layout. Writing it into the text prompt, the channel the generator is trained to obey, changes the image.

![Only the prompt works](../assets/prompt_channel.png)

## Method

![SPROUT](../assets/sprout.png)

```
p = σ(g_φ(h_t)) ∈ [0,1]^133                      presence twig on the trunk's features h_t (steps 6, 10, 14 of 20)
S = {object c kept with probability p_c}         sampled read
v = v_∅ + 3 (v_S − v_∅)                          classifier-free guidance with the prompt "a photo containing: S"
```

Trunks: Sana-0.6B (latent) and PixelDiT-1.3B (pixel space), each with a rank-8 LoRA so it follows object-list prompts. Twigs are trained on a stop-gradient copy of the last block, with `L = L_flow + 0.25 (L_seg + L_depth + L_presence)`.

## Results (200 held-out COCO images, same seeds for every method)

![SPROUT results](../assets/sprout_results.png)

| Generator | Method | KID ↓ | Legibility ↑ | CLIP-IQA ↑ | Unrecognisable ↓ |
|---|---|---|---|---|---|
| Sana | no loop | 3.86 | 3.06 | 0.798 | 0.337 |
| Sana | **SPROUT** (sampled) | **2.68** | **3.46** | **0.863** | **0.256** |
| PixelDiT | no loop | 5.47 | 2.88 | 0.749 | 0.311 |
| PixelDiT | **SPROUT** | **3.64** | **3.10** | **0.811** | **0.260** |

KID falls by 31% on Sana and 33% on PixelDiT. A threshold read (keep classes with `p_c > 0.5`) reaches KID 1.63 on Sana.

![SPROUT examples](../assets/sprout_examples.png)

### With training-free guidance (PAG, SEG)

![PAG and SEG](../assets/pag_seg.png)

| PixelDiT | KID ↓ | Legibility ↑ | CLIP-IQA ↑ | Unrecognisable ↓ |
|---|---|---|---|---|
| no loop | 5.47 | 2.88 | 0.749 | 0.311 |
| SEG | 5.55 | 2.91 | 0.708 | 0.271 |
| PAG (s = 0.25) | 2.99 | 2.98 | 0.687 | 0.261 |
| SPROUT | 3.64 | 3.10 | **0.811** | 0.260 |
| **PAG + SPROUT** | **2.96** | **3.21** | 0.750 | **0.191** |

SPROUT changes *what* is drawn, PAG *how sharply*; combined they give the best KID, legibility and unrecognisable area.

## Models

| Model | Hugging Face |
|---|---|
| Sana LoRA + twigs (trunk of the twig loop) | [`image/TB_sana_lora_twigs.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/TB_sana_lora_twigs.safetensors) |
| Sana presence twig (15k steps) | [`image/presence_twig.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/presence_twig.safetensors) |
| PixelDiT LoRA (rank 8, 8k steps) | [`pixeldit_lora.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/pixeldit_lora.safetensors) |
| PixelDiT twigs (segmentation, depth, presence) | [`pixeldit_twigs.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/pixeldit_twigs.safetensors) |

### Ablation models (PixelDiT)

| Ablation | What it tests | Model | Result |
|---|---|---|---|
| Feedback channel: residual adapter | the twig's predicted segmentation fed back into PixelDiT's token stream through a small residual adapter, instead of through the prompt | [`pixeldit_residual_adapter.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/ablations/pixeldit_residual_adapter.safetensors) | no change on any metric (legibility +0.01, not significant; KID 9.23 with and without the twig's layout) |
| Twig training: longer, separately trained presence twig | a fresh presence twig trained for 15k steps on the frozen LoRA trunk, instead of the 8k-step twig trained with the adapter | [`pixeldit_long_presence_twig.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/ablations/pixeldit_long_presence_twig.safetensors) | SPROUT KID 4.45 vs 3.64 for the main twig (200 test images) |
| Frozen trunk at 1024 px | a 3k-step presence twig on a fully frozen PixelDiT at its native 1024 px, with no adapter | [`pixeldit1024_frozen_presence_twig.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/ablations/pixeldit1024_frozen_presence_twig.safetensors) | SPROUT legibility 2.16 → 2.67 (+0.51, significant) |

## Where the code is

```
Sana
  configs/TB.yaml                    trunk + twigs training config
  twigs/sample/loop.py               the self-prompting loop (class-list twig loop)
  twigs/model/presence_backbone.py   presence twig
  twigs/cli.py                       train, presence_train, experiment_eval
  configs/eval/r5_main_*.json        evaluation variants
PixelDiT
  scripts/modal/train_tb.py, train_tb.sh, tb.conf   LoRA + three twigs training (one H100, 8k steps)
  scripts/ada/tb_eval.py             PixelDiT trunk with LoRA and twigs; SPROUT, PAG, SEG and PAG+SPROUT sampling
  scripts/ada/tb_gen1.sh             single-GPU generation (modes: main, guidance, ...)
  scripts/ada/tb_score.sh            scoring (KID, VLM legibility, CLIP-IQA, unrecognisable area)
  scripts/ada/compare_eval.py        shared scoring code
  scripts/ada/pag_sweep.sh           PAG guidance-scale sweep
  scripts/ada/tb_train_presence.sh   longer presence-twig ablation (train + evaluate)
  scripts/ada/presence1k.py, frozen_presence.py   frozen 1024 px presence-twig ablation
  scripts/ada/residual_pilot.py      residual-adapter feedback ablation
4_sprout_images/results/
  sana/                              Sana sheets, KID files and per-image scores
  pixeldit/                          PixelDiT summaries (summary_tb_*.json) and per-image scores (scores_tb_*.csv)
```

```bash
# Sana: train the trunk, train the presence twig, evaluate SPROUT
python -m twigs.cli --data DATA --runs RUNS train --config configs/TB.yaml --out R5_TB
python -m twigs.cli --data DATA --runs RUNS presence_train --ckpt RUNS/train/R5_TB/ckpt_6000.pt --out R5_presence_TB_long --steps 15000
# PixelDiT: generate and score SPROUT on the 200 test images
bash scripts/ada/tb_gen1.sh main 200
bash scripts/ada/tb_score.sh main $HOME/twigs-tb-eval 200
```
