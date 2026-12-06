# 5 · SPROUT-R: twigs for video editing (Wan 2.1)

**Task.** Given a frame and a text description of a change ("the dog moves left"), produce the next frame. The editor **W1** is Wan 2.1 VACE-1.3B with a rank-32 LoRA, trained on static-camera frame pairs from YouTube-VOS (113 held-out test edits) and evaluated on DAVIS (96 edits, never used for training or tuning).

A video editor decides whether the object moves within its first few sampling steps: the true mask supplied from step 0 raises mask IoU by +0.171, while the same mask supplied from step 10 adds only +0.015.

## Method: read one step, then restart

![SPROUT-R](../assets/sprout_r.png)

1. **Pass 1** runs the editor for a single step. A **silhouette twig** reads it and predicts, for every pixel, the probability `p` that the moved object will be there.
2. **Pass 2** restarts from the same noise with the twig's mask supplied from step 0.

The twig is trained only on very noisy inputs (`t ∈ [0.8, 1]`), so it must predict the change rather than copy it. Its read is pushed away from the current silhouette `m_src`:

```
m = 1[ p + λ (p − m_src) > 1/2 ]
```

This is classifier-free guidance on the twig, with "stay" as the null prediction. The **gated** policy pushes hard (λ = 3 with motion guidance) only when the twig predicts a move. The whole policy costs about 1.04 sampling passes.

## Results (gain over W1; * = 95% CI excludes 0)

![Video results](../assets/video_results.png)

| Dataset | Push | Mask IoU | Identity | Edit done (ours / W1) |
|---|---|---|---|---|
| YouTube-VOS | soft (λ = 0.5) | **+0.059*** | **+0.025*** | 0.912 / 0.947 |
| YouTube-VOS | gated | +0.036* | +0.008 | **0.947** / 0.938 |
| DAVIS (unseen) | soft (λ = 0.5) | +0.038* | **+0.038*** | 0.708 / 0.760 |
| DAVIS (unseen) | gated | **+0.044*** | +0.019 | **0.781** / 0.771 |

![Video examples](../assets/video_examples.png)

### The twig picks the best starting noise

Pass 1 costs one step, so we read the twig on four starting noises and keep the one where it is most confident, `conf(z) = mean over R of |2p − 1|`, then run the full edit from it.

![Seed search](../assets/seed_search.png)

| YouTube-VOS, 113 edits | Identity ↑ | Mask IoU ↑ | Edit done ↑ |
|---|---|---|---|
| one noise | 0.792 | 0.405 | 0.912 |
| 4 noises, pick at random | 0.795 | 0.407 | 0.912 |
| **4 noises, twig picks** | **0.823** | **0.417** | **0.938** |

At the same cost, the twig's pick raises identity by +0.027 [0.011, 0.045] over a random pick.

## Models

| Model | Hugging Face |
|---|---|
| Wan W1 next-frame editor (LoRA) | [`video/W1_wan_vace_lora.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/video/W1_wan_vace_lora.safetensors) |
| Wan silhouette twig | [`video/VT_silhouette_twig.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/video/VT_silhouette_twig.safetensors) |

## Where the code is

```
twigs/wan/                    Wan 2.1 VACE editor and the silhouette twig (MaskTwig) with its trainer
twigs/edit/                   frame-pair mining, edit evaluation, twig restart, gated policy, seed search
twigs/cli.py                  wan_data, wan_twig_train, edit_eval
configs/eval/r5_v*.json       video evaluation variants
scripts/analyze_edit.py       paired comparison against W1
scripts/gated_policy.py       gated push policy
scripts/modal/video_pilot.sh  seed-search run (Modal)
5_sprout_video/results/
  twig_restart/               per-edit scores and twig logs for every restart variant, example sheets
  editor_v2/                  editor training and evaluation scores
  seed_search_scores.csv      seed-search per-edit scores
```

```bash
python -m twigs.cli --data DATA --runs RUNS wan_twig_train --out VT_twig \
    --overrides '{"editor": "RUNS/wan/W1/ckpt_3000.pt", "skel": true, "txt_dim": 4096, "t_range": [0.8, 1.0], "steps": 1000}'
python -m twigs.cli --data DATA --runs RUNS edit_eval --name vt --no-baselines --subsets '[8]' \
    --ckpts '{"W1vt": {"kind": "wan", "lora_rank": 32, "ckpt": "RUNS/wan/W1/ckpt_3000.pt", "src_cfg": 1.5,
              "twig": "RUNS/wan/VT_twig/twig_1000.pt", "twig_steps": [1], "twig_restart": true,
              "twig_early_exit": true, "twig_extrap": 0.5}}'
```
