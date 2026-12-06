# Diffusion Twigs for images and video frames

Adapting **Diffusion Twigs with Loop Guidance** ([Mercatali et al., NeurIPS 2024](https://arxiv.org/abs/2410.24012)) from graphs to two new settings:

1. **Conditional image generation.** Sana-0.6B (frozen) + LoRA, conditioned on any subset of text, segmentation and depth.
2. **Next-frame video editing.** Given a frame and *only* a description of the change (text, the moved object's mask, or a target pose), produce the next frame. Wan 2.1 VACE + LoRA.

In both settings a small **twig** network reads the model's own denoising state and predicts a property of the final sample: which objects are present, or where the moved object will be. The prediction is fed back into generation, as the paper's loop guidance does.

**📄 Full interactive report: <https://aryamavmurthy.github.io/diffusion-twigs-image-video/report/>**
It has every table, the controls, the theory and an image viewer. Source: [`docs/report/`](docs/report/).

**🤗 Trained weights: <https://huggingface.co/Aryama/diffusion-twigs-image-video> (Sana, Wan) · <https://huggingface.co/Anivarth/diffusion-twigs-pixeldit> (PixelDiT)**
LoRA adapters and twig heads, safetensors, 214 MB in total. See [Pretrained weights](#pretrained-weights).

![Video twig restart, random test pairs](docs/results/r5/sheet_video_vtx.jpg)
<sub>Seeded random text edits from YouTube-VOS and DAVIS, not hand-picked. Columns: source frame, real next frame, W1 editor, W1 + twig restart.</sub>

---

## What works

All numbers are on held-out data, paired against the same model without the twig. ✓ means the 95% bootstrap CI excludes 0. Every claim has a content control (the same loop fed another image's twig output) and was pre-registered in [`docs/autoresearch_ledger.md`](docs/autoresearch_ledger.md).

### Images: twig self-prompting

When no caption is given, a class-presence twig reads the trunk's x̂₀ at a few sampling steps. Its prediction is turned into words ("a photo containing: person, dog, grass") and fed back through the model's own text pathway. The loop is discrete and closed, and the model prompts itself.

COCO test split, n = 200 images per setting:

| Setting | Variant | CLIP | Unrecognisable area | VLM legibility | KID ×100 ↓ |
|---|---|---|---|---|---|
| Depth only | no loop | 20.33 | 0.252 | 3.31 | 5.05 |
| | **twig loop (sampled read)** | **+0.355✓** | −0.022 | +0.035 | **3.91** |
| | shuffled list (control) | −0.715✗ | +0.016 | −0.120✗ | 5.88 |
| | oracle list (ceiling) | +1.310✓ | −0.027 | +0.150✓ | 3.45 |
| Unconditional | no loop | – | 0.337 | 3.06 | 3.86 |
| | **twig loop (threshold 0.5)** | – | **−0.207✓** | **+0.355✓** | **1.63** |
| | shuffled list (control) | – | −0.052✓ | +0.300✓ | 3.36 |

Sampled reads keep diversity where argmax reads collapse it (theory G1–G3). The shuffled control shows that the twig's *own* list is what makes samples realistic.

### Video: twig restart (an outer loop)

Feeding the twig's silhouette back *during* sampling does nothing, even with the true mask, because the editor commits to "move vs stay" in its first few steps (theory H4). What works is a **two-pass restart**, one Gibbs step on (frame, mask):
1. A silhouette twig reads pass 1 at step 1. It is trained only at high noise, sees the pose skeleton, and reads the edit text through FiLM.
2. Pass 2 re-samples from the same noise with that silhouette supplied as a mask from step 0.
3. The twig's probabilities are **extrapolated away from "stay"** before thresholding: `mask = 1[p + λ(p − source) > ½]`. This is CFG on the twig, and theory H5 shows it is the Bayes read under change-favouring costs.

Paired vs the W1 editor (Wan VACE + LoRA, dual guidance):

| Setting | Mask IoU | PSNR | Identity | VLM “change done” (twig vs W1) |
|---|---|---|---|---|
| YouTube-VOS text, λ = 0.5 | **+0.059✓** | +0.59✓ | +0.025✓ | 0.912 vs 0.947 (n.s.) |
| DAVIS text (unseen videos), λ = 0.5 | **+0.038✓** | +0.38✓ | +0.038✓ | 0.708 vs 0.760 (n.s.) |
| YouTube-VOS pose + text, λ = 0.5 | **+0.050✓** | +0.59✓ | +0.020✓ | – |
| YouTube-VOS text, λ = 3 + motion guidance | +0.038✓ | ≈0 | ≈0 | 0.947 vs 0.947 |
| DAVIS text, λ = 3 + motion guidance | +0.039✓ | ≈0 | ≈0 | 0.823 vs 0.760 |
| **twig-gated (recommended), YT text, fresh noise** | **+0.036✓** | **+0.26✓** | +0.008 | **0.947 vs 0.938** |
| **twig-gated (recommended), DAVIS text, fresh noise** | **+0.044✓** | **+0.25✓** | +0.019 | **0.781 vs 0.771** |
| twig-gated, YT pose + text | +0.045✓ | +0.24✓ | −0.007 | – |

**Recommended: the twig-gated policy.** The twig's own read of pass 1 decides per clip. Where it predicts a move (overlap with the source mask < 0.85), the restart uses λ = 3 with W1's motion guidance. Otherwise it uses λ = 0.5. This is the only setting that improves localisation and fidelity with no loss in edit strength or identity. It was confirmed in a pre-registered run on fresh noise and on unseen DAVIS videos. Its parts alone fall short: λ = 0.5 alone drops DAVIS change done to 0.667✗, and motion guidance everywhere costs identity (−0.020✗). A shifted-silhouette control drops mask IoU by about 0.08✗, so pass 2 really follows the twig.

## What did not work

Each of these is recorded with its numbers in the ledger, and most were predicted by the theory:
- A continuous co-evolving stem loop (twig states injected into the trunk).
- Routing the twig's layout into the segmentation condition, and loop-aware training.
- In-trajectory video feedback.
- Releasing the video mask after the commitment steps.
- Stage 1's feedback variant C vs B ([`docs/RESULTS.md`](docs/RESULTS.md)).

Remaining limitations: the gated policy's PSNR gain (+0.25) is about half that of λ = 0.5 alone, and text-only edits still have lower absolute mask IoU than pose-guided ones.

## Theory

- [`docs/twigs_theory.md`](docs/twigs_theory.md) and [`docs/twigs_theory_ext.md`](docs/twigs_theory_ext.md): when a supplied stem is redundant (Props 1–5), why routing is neutral, and Theorem R.
- [`docs/twigs_theory_r5b.md`](docs/twigs_theory_r5b.md):
  - G1–G3: argmax vs sampled reads, and diversity.
  - F1: set conditioning and twig recall.
  - H1–H4: the video outer loop as a Gibbs step and commitment time.
  - H5: the extrapolated read as a cost-sensitive Bayes read.

  Each result comes with toy checks (`scripts/theory/`) and a scorecard against the real runs.

## Repository layout

```
twigs/             library
  model/           Sana trunk, twig heads, condition encoders
  sample/          samplers, the class-list twig loop (loop.py), routing
  train/           LoRA training loop and losses
  data/            COCO preprocessing, condition rendering, masking
  eval/            metrics, paired bootstrap, KID, VLM judge, image eval runner
  edit/            frame-editing data mining, Sana editor, edit evaluation (incl. twig restart)
  wan/             Wan 2.1 VACE editor, silhouette twig (MaskTwig) and its trainer
  cli.py           single entry point (python -m twigs.cli ...)
configs/           training configs (A, B, C, H*, T*) and eval variant specs (configs/eval/*.json)
scripts/           analysis (analyze_edit.py, posthoc_gate.py, sheets), theory toys, cluster scripts
tests/             unit tests
docs/
  RESULTS.md       Stage 1 (twig heads vs feedback) results
  RESULTS_v2.md    method search, frame editing, and Diffusion Twigs end to end (§4)
  autoresearch_ledger.md   every hypothesis, pre-registered before its run, with its outcome
  plans/           the written plans
  results/         CSVs, logs and image sheets behind every number
  report/          the interactive HTML report (also on GitHub Pages)
modal_app.py       Modal entry points used for Stage 1 and early Stage 2
```

A separate [`twigs-reproduction/`](twigs-reproduction/) directory holds the molecular-graph side of
the project: a QM9 reproduction of the original Diffusion Twigs paper warm-started from JODO, a
training-free 2.17x inference speedup via predictive feature caching, and LoRA weight-programming
pilots. It has its own README with results and weight links.

## Pretrained weights

All trained weights are public on the Hugging Face Hub, in three repos:
[`Aryama/diffusion-twigs-image-video`](https://huggingface.co/Aryama/diffusion-twigs-image-video) (Sana and Wan models),
[`Anivarth/diffusion-twigs-pixeldit`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit) (PixelDiT models) and
[`Anivarth/Diffusion_twigs`](https://huggingface.co/Anivarth/Diffusion_twigs) (the QM9 molecular model).
The base models (Sana-0.6B, PixelDiT-1.3B, Wan 2.1 VACE-1.3B) stay frozen and download from their own repos; the release contains only what we trained.

| Model | Hugging Face link | Rebuilt as | Used for |
|---|---|---|---|
| Sana conditional model (seg/depth/box + object-list prompt) | [`image/H6_sana_lora.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/H6_sana_lora.safetensors) | `RUNS/train/main_H6/ckpt_6000.pt` | conditional generation |
| Sana LoRA + twigs (trunk of the twig loop) | [`image/TB_sana_lora_twigs.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/TB_sana_lora_twigs.safetensors) | `RUNS/train/R5_TB/ckpt_6000.pt` | SPROUT on Sana |
| Sana presence twig (15k steps) | [`image/presence_twig.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/image/presence_twig.safetensors) | `RUNS/train/R5_presence_TB_long/presence_15000.pt` | SPROUT on Sana |
| PixelDiT LoRA (rank 8, 8k steps) | [`pixeldit_lora.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/pixeldit_lora.safetensors) | `PixelDiTTB` in `scripts/ada/tb_eval.py` | SPROUT on PixelDiT |
| PixelDiT twigs: segmentation, depth, presence | [`pixeldit_twigs.safetensors`](https://huggingface.co/Anivarth/diffusion-twigs-pixeldit/blob/main/pixeldit_twigs.safetensors) | `PixelDiTTB` in `scripts/ada/tb_eval.py` | SPROUT on PixelDiT |
| Wan W1 next-frame editor (LoRA) | [`video/W1_wan_vace_lora.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/video/W1_wan_vace_lora.safetensors) | `RUNS/wan/W1/ckpt_3000.pt` | video editing baseline |
| Wan silhouette twig | [`video/VT_silhouette_twig.safetensors`](https://huggingface.co/Aryama/diffusion-twigs-image-video/blob/main/video/VT_silhouette_twig.safetensors) | `RUNS/wan/VT_twig/twig_1000.pt` | SPROUT-R (twig restart) |
| QM9 molecular Twigs (α, μ), warm-started from JODO | [`Anivarth/Diffusion_twigs`](https://huggingface.co/Anivarth/Diffusion_twigs) | `last.pt` (model + EMA + optimizer state) | molecular reproduction, see [`twigs-reproduction/`](twigs-reproduction/) |

```bash
python scripts/checkpoints.py fetch RUNS    # downloads and rebuilds the .pt layout above; then use --runs RUNS
```

The files are weights-only safetensors, with each run's training config in the metadata. `scripts/checkpoints.py export` re-creates them from training outputs.

## Reproducing

Python 3.12 and one 48 GB GPU per job (L40S / A100 / H100).

```bash
pip install "torch==2.14.1" torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest tests -q
```

Model weights come from the Hugging Face Hub. [`scripts/turing/setup.sh`](scripts/turing/setup.sh) lists them: Sana 600M, Wan 2.1 VACE, Mask2Former, Depth Pro, Depth Anything V2, CLIP, DINOv2, ViTPose and Qwen2.5-VL-7B. Data is COCO 2017, YouTube-VOS 2019 and DAVIS 2017. `python -m twigs.cli --data DATA --runs RUNS wan_data` mines the static-camera frame pairs.

Every experiment is a `twigs.cli` subcommand. Variants are given as JSON. The exact specs used are in `configs/eval/` and in the ledger.

```bash
# image: train the trunk, train the presence twig, then evaluate the twig loop on the test split
python -m twigs.cli --data DATA --runs RUNS train --config configs/TB.yaml --out R5_TB          # -> RUNS/train/R5_TB/ckpt_6000.pt
python -m twigs.cli --data DATA --runs RUNS presence_train --ckpt RUNS/train/R5_TB/ckpt_6000.pt \
    --out R5_presence_TB_long --steps 15000
# configs/eval/r5_main_p2.json lists the variants (no loop, twig loop reads, shuffled control, oracle list);
# its checkpoint paths point at our cluster scratch, so edit them to your RUNS directory first.
python -m twigs.cli --data DATA --runs RUNS experiment_eval --name main --split test --n-ids 200 \
    --subsets '[0, 4]' --ckpts "$(cat configs/eval/r5_main_p2.json)"

# video: train the text-reading silhouette twig, then evaluate the twig restart
python -m twigs.cli --data DATA --runs RUNS wan_twig_train --out VT_twig \
    --overrides '{"editor": "RUNS/wan/W1/ckpt_3000.pt", "skel": true, "txt_dim": 4096, "t_range": [0.8, 1.0], "steps": 1000}'
python -m twigs.cli --data DATA --runs RUNS edit_eval --name vt --no-baselines --subsets '[8]' \
    --ckpts '{"W1vt": {"kind": "wan", "lora_rank": 32, "ckpt": "RUNS/wan/W1/ckpt_3000.pt", "src_cfg": 1.5,
              "twig": "RUNS/wan/VT_twig/twig_1000.pt", "twig_steps": [1], "twig_restart": true,
              "twig_early_exit": true, "twig_extrap": 0.5}}'
python scripts/analyze_edit.py BASELINE.csv RUNS/edit_eval/vt/edit_scores.csv --refs W1_3k_dual15
```

[`scripts/turing/`](scripts/turing/) holds the Slurm wrappers we used. Set `SBATCH_ACCOUNT` before running `sbatch`.

## Compute

Stage 1 and early Stage 2 ran on Modal ($44.59 in total). Everything after that ran on a university GPU cluster with at most 4 × L40S. [`docs/compute_log.md`](docs/compute_log.md) records every decision.

## Credits

- Diffusion Twigs: Mercatali et al., NeurIPS 2024 ([paper](https://arxiv.org/abs/2410.24012), [code](https://github.com/Aalto-QuML/Diffusion_twigs)).
- Models: [Sana](https://github.com/NVlabs/Sana), [Wan 2.1 / VACE](https://github.com/Wan-Video/Wan2.1), Mask2Former, Depth Anything V2, Depth Pro, DINOv2, ViTPose, Qwen2.5-VL.
- Data: COCO, YouTube-VOS and DAVIS.
