# 3 · Conditional generation with twigs (Sana)

We grow twigs on a frozen text-to-image generator, [Sana-0.6B](https://github.com/NVlabs/Sana), and let it follow a given layout: any combination of a **caption**, a **segmentation map**, a **depth map** and **object boxes** (15 combinations). The twigs (segmentation and depth heads) read a stop-gradient copy of the trunk's features, so they never change the trunk.

![Sana and PixelDiT](../assets/sana_pixeldit.png)

![Twigs on a frozen generator](../assets/image_twigs_architecture.png)

## Method

![Conditional generation pipeline](../assets/conditional_pipeline.png)

1. **Sharp map inputs.** Segmentation and depth are rendered at 512 px and encoded by Sana's frozen autoencoder; every pixel also gets a learned embedding of its object class. The result is added to the image tokens: `z_cond = AE(maps_512) + E_class[seg]`.
2. **The map's objects, written as text.** The classes in the segmentation map are listed and appended to the caption: `caption ⊕ "a photo containing: bed, person, lamp"`.
3. **Training and sampling.** Rank-8 LoRA on the frozen trunk, 6k steps on 15k COCO images, random input subsets (10% none), one joint guidance `ṽ = v(∅) + 3 (v(c, maps) − v(∅))`.

The baseline is the same frozen Sana + LoRA trained on the same inputs, with maps encoded at 64×64 and no object list.

## Results (200 test images × 15 input combinations)

| Metric | Baseline | Ours | Change |
|---|---|---|---|
| Layout match (mIoU) ↑ | 0.352 | **0.481** | **+37%** |
| Object boxes found (recall) ↑ | 0.289 | **0.394** | **+36%** |
| Depth error (RMSE) ↓ | 0.103 | **0.095** | −0.007 |
| Hallucinated area ↓ | 26.6% | **20.0%** | −6.6 pts |
| Legibility (1–5) ↑ | 3.62 | **3.67** | +0.05 |
| Caption match (CLIP) ↑ | **25.28** | 24.99 | −0.29 |

All changes are significant (95% paired bootstrap). The method closes 57% of the layout gap between the baseline and real photos (mIoU 0.58).

![Conditional examples](../assets/conditional_examples.png)

## Model

| Model | Hugging Face |
|---|---|
| Sana conditional model (LoRA + segmentation/depth/box encoders, object-list prompts) | [`image/H6_sana_lora.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/H6_sana_lora.safetensors) |

## Where the code is

The image and video code is one Python package at the repository root (`twigs/`).

```
configs/H6.yaml               our method (training config)
configs/A.yaml                baseline
configs/base.yaml             shared settings
twigs/model/                  Sana trunk, condition encoders, twig heads
twigs/data/                   COCO preprocessing, map rendering at 512 px, class-list prompts
twigs/train/                  LoRA training loop and losses
twigs/eval/                   mIoU, box recall, depth error, hallucination, VLM legibility, KID, paired bootstrap
twigs/cli.py                  entry point: train, experiment_eval, ...
3_conditional_generation/results/
  v2/                         test-split comparison (test_full_v1*.csv) and example sheets
  stage1_main/, stage1_followup/, stage1_pilot/, checks/   first-stage runs and sanity checks
```

```bash
python -m twigs.cli --data DATA --runs RUNS train --config configs/H6.yaml --out main_H6
```
