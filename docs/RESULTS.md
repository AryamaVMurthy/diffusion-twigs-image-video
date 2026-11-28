# Image Twigs, Stage 1: Results

**TL;DR.** At this budget (15k COCO images, 6k LoRA steps, frozen Sana-0.6B), feeding the evolving twig states back into the trunk (**C**) does **not** improve condition adherence over auxiliary twig heads alone (**B**). In the original setup, the auxiliary twig losses *hurt* RGB adherence (B < A on mIoU, box recall and CLIP, all significant). A follow-up with stop-gradient twig heads removes that penalty (B_sg ≈ A). Feedback (C_sg) is still at parity with B_sg. The trunk *depends* on the evolving states, since switching feedback off at inference hurts C/C_sg a lot. But it does not use their image-specific content: shuffling in another image's states barely matters. The success criterion (C > B on supplied-condition metrics, with no realism or latency regression) is **not met**.

Everything was run end to end on Modal for **$22.73 of compute** (fully covered by credits). The plan is [plans/2026-11-26-image-twigs-stage1.md](plans/2026-11-26-image-twigs-stage1.md) and the decision log is [compute_log.md](compute_log.md).

---

## 1. What was run

| Item | Setting |
|---|---|
| Trunk | Sana 600M 512px (diffusers), frozen; DC-AE f32c32; Gemma-2-2B text (cached) |
| Trainable | rank-8 LoRA on attention q/k/v/out (self + cross), 4.1M params. Fixed-condition encoders (64×64 inputs). Evolving-state encoders, zero-init injection before blocks 0/9/18, twig heads. C: 9.56M trainable |
| Data | 15,000 COCO train2017 (2 captions each). 700 val (debug 10 / pilot 50 / **test 200** / reserve 440). 1,000 val crops as the KID reference |
| Conditions | text, seg (133 panoptic classes), relative depth (Depth Anything V2 Small), boxes (80 classes). 4M-style random subsets + 10% empty set + 30% partial masking |
| Training | batch 32, AdamW (LoRA 1e-4, new 3e-4), 6,000 steps (the 4k→6k extension rule fired), H100, about 19–28 min per variant |
| Sampling | DPM-Solver++(2M), flow shift 3, 20 steps. Joint-condition CFG with **s\* = 3.0** (chosen on the pilot with A only; KID-constrained) |
| Evaluation | 200 test images × 15 subsets × variant, 1 seed, shared noise across variants and subsets. CLIPScore (ViT-L/14), Mask2Former-L mIoU, Depth Pro (affine-aligned RMSE / Spearman), DETR-R50 box recall@0.5 / AP50, KID. Paired bootstrap over image IDs (2,000 resamples) |

**Deviations from the PDF** (all logged before test metrics in [compute_log.md](compute_log.md)):
- **x0-parameterised twig heads (D20).** The PDF's direct-velocity heads see the noisy state only through a 64-channel encoding, so they cannot output 133/80 noise channels. The overfit loss stuck at Var(ε) = 1.0. With x0 heads and v = (z_t − x̂₀)/max(t, 0.05), it fell 3.96 → 0.08.
- **Data and compute scale:** 15k images, batch 32, 6k steps.
- **Sampler and guidance:** DPM-Solver++(2M) as the sampler, and joint CFG = 3.0 instead of 1.
- **Fixed-condition resolution:** 64×64 instead of 16×16.
- **Test split:** 200 test images.

## 2. Main result: A vs B vs C

Each image is averaged over the subsets that *supply* the modality, then bootstrapped over the 200 image IDs. ✗ marks a CI excluding 0 in the unfavourable direction. ✓ marks one in the favourable direction.

| metric | A | B | C |
|---|---|---|---|
| CLIPScore ↑ | 25.28 [24.89, 25.68] | 25.06 [24.68, 25.45] | 25.17 [24.78, 25.55] |
| mIoU ↑ | 0.352 [0.329, 0.374] | 0.321 [0.299, 0.342] | 0.314 [0.293, 0.335] |
| seg pixel acc ↑ | 0.705 [0.677, 0.732] | 0.684 [0.653, 0.713] | 0.680 [0.651, 0.710] |
| depth Spearman ↑ | 0.875 [0.854, 0.895] | 0.867 [0.848, 0.885] | 0.859 [0.837, 0.879] |
| depth RMSE ↓ | 0.103 [0.096, 0.109] | 0.106 [0.100, 0.113] | 0.111 [0.104, 0.117] |
| box recall@0.5 ↑ | 0.290 [0.259, 0.326] | 0.268 [0.237, 0.304] | 0.264 [0.234, 0.299] |
| matched-box IoU ↑ | 0.795 [0.783, 0.807] | 0.795 [0.784, 0.809] | 0.792 [0.779, 0.805] |
| AP50 ↑ (box subsets) | 0.208 | 0.192 | 0.190 |
| KID ×10³ ↓ (3,000 images each) | **9.17** ± 0.62 | 10.35 ± 0.61 | 10.17 ± 0.66 |

| metric | **C − B (primary)** | B − A | C − A |
|---|---|---|---|
| CLIPScore | +0.112 [−0.030, +0.253] | −0.227 [−0.367, −0.096] ✗ | −0.116 [−0.276, +0.043] |
| mIoU | −0.006 [−0.015, +0.009] | −0.031 [−0.041, −0.018] ✗ | −0.038 [−0.045, −0.020] ✗ |
| depth Spearman | −0.008 [−0.020, +0.002] | −0.008 [−0.019, +0.002] | −0.016 [−0.031, −0.002] ✗ |
| depth RMSE | +0.004 [+0.001, +0.008] ✗ | +0.004 [+0.001, +0.006] ✗ | +0.008 [+0.005, +0.011] ✗ |
| box recall | −0.005 [−0.012, +0.003] | −0.022 [−0.029, −0.015] ✗ | −0.027 [−0.035, −0.019] ✗ |

- **Per subset** (15 subsets × supplied metrics = 72 cells): C − B is significant in 7 cells, and only 1 of them favours C (CLIP with all four conditions). Figure: [results/main/main_by_subset.png](results/main/main_by_subset.png).
- **Evaluator ceilings** (same evaluators run on the real test images vs their own conditions): CLIP 25.75, mIoU 0.627, depth ρ 0.903, box recall 0.693. Generated images reach the ceiling on depth and CLIP, about 56% of it on mIoU, and about 42% on box recall.
- **Text-only**: A/B/C stay within frozen Sana's CLIP (26.2 at the same CFG). LoRA training did not degrade the text pathway.
- **Unprovided conditions** (agreement with reference maps that were *not* supplied, 50 images): low and equal across variants (e.g. mIoU about 0.12). The model does not hallucinate the hidden layout.

## 3. Does C actually use the feedback? (inference interventions, same weights)

C(on) − C(intervention), with * for significant. Positive means feedback helps, except for depth RMSE.

| intervention | all four conditions | single-condition subsets |
|---|---|---|
| **off** (zero evolving features) | CLIP +0.66\*, box recall +0.028\*, depth ρ −0.024\* | box-only box recall −0.019\* and depth-only RMSE +0.010\* (feedback hurts both) |
| **frozen** (inject initial noise) | CLIP +0.98\*, depth RMSE +0.007\* | text+seg CLIP +1.25\* |
| **shuffled** (another image's states) | mostly n.s. | box recall +0.014\* |
| **oracle** (ground-truth noisy twig states, 20 images) | no gain over C's own states (box recall even 0.04 lower) | n/a |

C relies on its twig states (removing them shifts outputs significantly, in mixed directions). But even *ground-truth* twig states give no gain when all conditions are supplied: the fixed conditions already carry that information. The trajectory study (all four conditions, 10 images, [results/main/trajectory.png](results/main/trajectory.png)) shows C lagging B early on CLIP, mIoU and box recall at steps 5–10 and converging by step 20.

## 4. Follow-up: stop-gradient twig heads (B_sg, C_sg)

**Motivation:** B < A means the twig losses interfere with RGB through the shared LoRA trunk, and that might mask a feedback benefit. In B_sg/C_sg, the twig losses train only the heads and twig encoders. C_sg's trunk can still learn to use the injected states through the RGB loss. The setup matches the main study exactly: same data, seeds, steps, s\* and test images. It was frozen before evaluation ([results/followup/freeze.json](results/followup/freeze.json)).

| metric | A | B_sg | C_sg | C_sg − B_sg | B_sg − A |
|---|---|---|---|---|---|
| CLIPScore | 25.28 | 25.17 | 25.21 | +0.037 [−0.129, +0.187] | −0.112 [−0.234, +0.005] |
| mIoU | 0.353 | 0.346 | 0.341 | −0.005 [−0.019, +0.006] | −0.007 [−0.016, +0.007] |
| depth Spearman | 0.875 | 0.875 | 0.881 | +0.006 [−0.003, +0.015] | −0.000 [−0.006, +0.005] |
| depth RMSE | 0.103 | 0.103 | 0.103 | +0.001 [−0.002, +0.003] | +0.000 [−0.002, +0.002] |
| box recall | 0.291 | 0.286 | 0.280 | −0.006 [−0.013, +0.001] | −0.005 [−0.011, +0.002] |
| AP50 | 0.208 | 0.203 | 0.206 | | |
| KID ×10³ | 9.18 | **8.88** | 9.59 | | |

- **Stop-gradient fixes the interference:** B_sg − A is not significant on any metric, and B_sg has the best KID of all five variants.
- **Feedback is still at parity:** C_sg − B_sg is not significant on any modality metric. Per subset, 3 of 72 cells favour C_sg (depth ρ in text+depth and text+depth+box) and 4 go against it.
- **C_sg depends on its feedback even more than C does.** Turning it off at inference costs mIoU −0.042\* (seg only) / −0.064\* (text+seg) and CLIP −1.24\* to −1.79\*. But shuffling in another image's states changes almost nothing (only box recall +0.019\*). **The trunk uses the evolving states as an in-distribution signal, not for their image-specific content.**

## 5. Other checks

- **Partial conditions** (20 images, 25/50/75% masked cells, 50% of boxes removed): adherence on the *visible* region degrades smoothly with masking for all variants (e.g. A mIoU 0.23 → 0.16 → 0.11 at 25/50/75%). There is no consistent C advantage. [results/main/partial_masking.csv](results/main/partial_masking.csv)
- **Solver check** (pilot, 25 images, Euler-20 vs DPM-20): C − B is small and mixed under both solvers, so the conclusion is not a solver artefact.
- **CFG sweep** (A only, pilot): adherence rises up to s = 3–4.5. KID is best at s = 2 (7.5e-3) and worst at 4.5 (10.5e-3). The pre-registered rule picked s\* = 3.0.
- **Cost** (H100, 20 steps): A 1.06 s, B 1.07 s, C 1.07 s per batch at CFG 1 (2.0–2.1 s at CFG 3). C adds about 1–3% latency and no memory. Trainable params: A 8.4M, B/C about 9.6M.
- **Qualitative** ([results/main/contact_main.jpg](results/main/contact_main.jpg)): all variants follow seg/depth layouts closely. Failure modes are shared across variants:
  - box-only generations lose semantics (wrong scene; boxes give only class rectangles);
  - seg-only needs text for the right object *classes* (mIoU 0.24 seg-only vs 0.44 with text);
  - joint CFG oversaturates seg-only images at higher s.

## 6. Bugs found and fixed during the run (before any test metric)

1. The batch sampler counted chunks instead of indices (CPU trainer test).
2. Direct-v twig heads plateaued at Var(ε) (overfit test). Fixed with x0 heads (D20).
3. The fp32 DC-AE decode ran out of memory at batch 32 on the A10G; decode is now chunked.
4. HF Depth Pro's raw output is already inverse depth. Inverting it again gave Spearman −0.92 (debug run), so debug and sweep were rescored from the saved PNGs.
5. The pooled-mIoU bootstrap was biased under resampling. Absolute mIoU uses a normal interval from the bootstrap SE; paired differences use the percentile interval.

## 7. Limitations

- One training seed and one sampling seed. 200 test images. The 16×16 twig grid limits detail. Box unions lose instance identity.
- The evaluators produce pseudo-labels. Depth agreement is against DA-V2 maps, not true depth.
- The **blind preference study was not run** (it needs human raters). The page is ready at [results/main/preference.html](results/main/preference.html), with the answer key in `preference_key.json`.
- The "oracle" diagnostic only covers all-four subsets, where twig states are redundant with the fixed conditions. Feedback would be most likely to help when conditions are missing, and those subsets show no gain either.
- The negative result holds at this scale: LoRA rank 8, 6k steps, 15k images. A full fine-tune or a longer schedule might use the feedback differently.

## 8. Compute

| Stage | GPU | Approx. cost |
|---|---|---|
| COCO prep + preprocessing (15.7k images, 33.5k captions) | CPU + A10G | ≈ $1.2 |
| GPU checks, overfit ×2, smoke on A10G + H100 | A10G / H100 | ≈ $1.0 |
| Main training A/B/C to 6k steps | H100 ×3 | ≈ $4.5 |
| Debug / CFG sweep / pilot / rescoring | A10G | ≈ $2.5 |
| Main eval (14.6k rows) + timing | H100 ×4 | ≈ $5.5 |
| Follow-up: B_sg/C_sg training + eval (12k rows) | H100 | ≈ $7 |
| **Total** | | **$22.73** (credits; $0 billed) |

## 9. Reproduce

```bash
modal run modal_app.py::env_check
modal run --detach modal_app.py::prepare_coco
modal run --detach modal_app.py::run_preprocess
modal run modal_app.py::gpu_checks
modal run --detach modal_app.py::launch_train --configs A,B,C --steps 4000 --tag main
modal run --detach modal_app.py::launch_train --configs A,B,C --steps 6000 --tag main --resume ckpt_4000.pt
modal run modal_app.py::write_manifest --name main --kind main --cfg 3.0
modal run --detach modal_app.py::launch_eval --name main --n 4 --ckpts '{"A": "/runs/train/main_A/ckpt_6000.pt", "B": "...", "C": "..."}'
modal run modal_app.py::report --name main
```

Local tests: `pytest -q tests` (38 tests: the data pipeline, model wrapper semantics, trainer resume and matched streams, solvers, metrics, bootstrap, and the eval/report pipeline end to end).
