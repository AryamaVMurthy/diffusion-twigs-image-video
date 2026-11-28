# Autoresearch v2: high-res control, consistency checks, and frame editing

**Goal:** Use the remaining budget to (1) upgrade evaluation with same-segmenter, grid-level and *consistency/legibility* checks, (2) make the model see segmentation, depth, boxes and pose at much higher resolution, (3) move from image generation to **frame editing**: given a source frame plus a change (the moved object's new mask, box or pose, or a text description of the change), generate the edited frame. Then (4) re-test twig-style feedback where it can actually add information.

**Builds on:** [2026-11-26-image-twigs-stage1.md](2026-11-26-image-twigs-stage1.md) and [../RESULTS.md](../RESULTS.md). Diagnosis from the inspection: twigs were a readout of the trunk, spatial conditions carried geometry but not class identity, control was coarse (64×64 → 16×16 tokens), and colour defaulted to saturated red without text.

---

## 0. Budget, workspace, guardrails

| Item | Value |
|---|---|
| Spent so far | $23.82 (all credits) |
| **Hard cap for this round** | **$50 total** (≈ $26 of new compute) |
| Planned core (R0 + R1 + R3) | ≈ $19 + 25% contingency ≈ **$24** → total ≈ $48 |
| Tier 2 (R2 twig v2, scale-ups) | ≈ $7 to $25 more, **only with explicit approval** |
| Workspace | One dedicated Modal workspace, pinned per command with `MODAL_PROFILE`. Workspace spend limit set to cover the planned budget ($50 cap). |
| GPUs | H100 for training and bulk eval (cheapest per step); A10G for preprocessing, the VLM-judge calibration and small pilots |
| Spend gates | after R0 ≤ $27, after R1 ≤ $37, after R3 ≤ $48. Over a gate by more than $2 → stop and report. |

Autoresearch protocol (applies to every experiment below):
1. **Pre-register** the hypothesis, the primary metric and the decision rule in `docs/autoresearch_ledger.md` *before* the run.
2. **Pilot first:** 50 images (image setting) or 100 pairs (edit setting), all metrics, about $0.5. Only methods that pass the pilot's go/no-go get a full run.
3. **Matched comparisons only:** same data, seeds, steps and sampler as their baseline. One change per experiment.
4. Every claim gets a paired bootstrap over image/pair IDs. Every method must pass the **consistency gate** (R0.3) as well as improving adherence. A method that wins adherence but makes images less legible is rejected.
5. CPU tests on the tiny Sana for every new code path before any GPU run (same discipline as v1).

---

## R0. Evaluation suite v2 (≈ $2)

### R0.1 Segmentation, done three ways
| Metric | Reference | Why |
|---|---|---|
| mIoU vs COCO GT (current) | original COCO panoptic | adherence to the condition actually supplied |
| **mIoU vs same-segmenter** | Mask2Former run on the *original* photo | cancels evaluator bias (the real-image ceiling becomes 1.0 by construction) |
| **Grid mIoU @16 and @64** | GT and prediction both area-pooled to 16×16 / 64×64, argmax per cell | layout adherence at the resolution the model was given |
| **Class-agnostic segment IoU** | mean best-IoU of each GT segment with any predicted segment, ignoring class | separates *geometry* from *semantics* (the v1 inspection showed bed→sofa with perfect geometry) |

Predicted segmentation maps are saved (uint8, 128×128) so later metrics never need regeneration.

### R0.2 Depth, boxes and pose
- Depth: unchanged (affine-aligned RMSE/Spearman at 512 and 16×16).
- Boxes: recall@0.5 plus a **class-agnostic recall** (any detection with IoU ≥ 0.5), the same split as segmentation.
- Pose (edit setting): ViTPose-base on the generated frame vs the target keypoints, PCK@0.1 and OKS.

### R0.3 Consistency and legibility checks (new, mandatory)
"The image should be decent and legible, not random stuff that doesn't exist." Five complementary checks:

| Check | How | Pass direction |
|---|---|---|
| **VLM legibility judge** | Qwen2.5-VL-7B-Instruct, deterministic prompt. Returns JSON with `legible` (1–5: objects recognisable, no malformed or garbled things), `nonexistent_objects` (yes/no + list), `artifacts` (1–5). The prompt is frozen in `twigs/eval/judge.py`. | higher legible, fewer nonexistent objects |
| **Unrecognisable-area fraction** | fraction of pixels where Mask2Former's max class probability is < 0.5 | lower |
| **Hallucination rate (CHAIR-style)** | classes covering > 1% of the generated image that appear in neither the reference segmentation nor the caption | lower |
| **No-reference quality** | CLIP-IQA (torchmetrics) “good/bad photo”, “sharp/blurry” | higher |
| **Realism** | KID vs real crops (existing) | lower |

**Judge validation (required before any judge number is reported):** 300 real val crops, 300 corrupted versions (patch shuffle, heavy blur, colour inversion, Sana outputs with random conditions mismatched to their caption), and 300 current A outputs. The judge must rank real > A > corrupted with AUROC ≥ 0.85 between real and corrupted, otherwise the prompt is fixed first. Seeds and temperature 0 make it deterministic.

**Consistency gate:** a new method is acceptable only if its VLM legibility mean is not significantly worse than its baseline's (paired bootstrap CI excludes −0.2) and its hallucination rate is not significantly higher.

### R0.4 Re-score v1 outputs
Run R0.1 to R0.3 on the saved v1 PNGs (A, B, C, B_sg, C_sg; 100 test images × 15 subsets) plus the ceilings. This gives the new baseline numbers without regenerating anything.

---

## R1. High-resolution control for the image setting (≈ $8.5)

Problem: conditions reach Sana at 64×64 → 16×16 tokens and class identity is weakly used. Three methods, each matched to v1's A recipe (rank 8, batch 32, 6k steps, s* = 3.0) unless noted:

| ID | Method | What changes | Hypothesis |
|---|---|---|---|
| **H1** | **Hint latents** | Render each spatial condition as a 512 px RGB image: seg as a fixed class palette, depth as grey, boxes drawn as class-coloured outlines plus filled class tints. Encode each with the frozen **DC-AE** to 32×16×16 latents (the same compression the RGB uses, so 512 px edges survive in 32 channels per token). A zero-init 1×1 projection adds them to the existing injection. Visibility masks multiply the hint latents per token. | Full-resolution geometry improves grid and class-agnostic IoU and box recall |
| **H2** | **H1 + class embeddings** | Per-pixel class IDs at 128×128 go through a learned `nn.Embedding(134, 32)` and three stride-2 convs to 16×16 (panoptic and box classes). Replaces the 133-channel fraction maps. | Fixes class identity (bed→sofa, cat→sheep) without needing text |
| **H3** | **ControlNet branch** | A diffusers `SanaControlNetModel`-style trainable copy of the first 7 transformer blocks, fed the H2 condition features, with zero-init outputs into `controlnet_block_samples` (the mechanism already used). About 150M extra trainable params. | Branch capacity is what was missing |

Preprocessing: hint renders and DC-AE latents for 15.7k images × 3 modalities on the A10G (≈ $0.8, cached). Partial masking zeroes hint-latent tokens using the same 16×16 cell masks. Box removal drops boxes from the class-embedding path only and is documented as a limitation of H1.

Run order and decisions:
1. Pilot H1 at 2k steps on 50 images: go if grid-mIoU@16 or class-agnostic IoU improves by ≥ 0.02 over v1 A at 2k with the consistency gate passed.
2. Full runs of H1 and H2 (6k steps) on 100 images × 15 subsets.
3. H3 only if H2 beats H1 on class mIoU, or if H1 and H2 both plateau below the ceiling with clear headroom.
4. The best of H1/H2/H3 becomes **A*** (the new image baseline) and the backbone for R2 and R3.

Also fold in two cheap fixes as config switches, tested on A* only:
- **Split guidance:** separate CFG scales for text and for spatial conditions (`v = v_∅ + s_t(v_text − v_∅) + s_c(v_all − v_text)`), which targets the red over-saturation. Sweep (s_t, s_c) ∈ {2, 3} × {1, 2} on the pilot.
- **Void channel:** an explicit "unknown" flag for void pixels, distinct from masked-out cells. Targets the black frames.

---

## R2. Twig v2 (Tier 2, ≈ $7, only after approval)

Only where twigs can carry information the trunk lacks:
- **T1 depth-only twig** with **x̂₀ feedback from the previous step**, active only when t < 0.6. Depth was the one twig that worked (ρ 0.94–0.96), and late feedback avoids the noise-dominated early steps.
- **T2 twig branch:** a 4-block transformer branch on 16×16 tokens with cross-attention to the trunk, so the twig is not a readout of the same hidden state. Seg twig trained with cross-entropy on class logits instead of MSE on fractions.
- Primary test: the **text-only** and **partially masked** subsets, scored by internal consistency (image vs own twig) and the R0.3 legibility checks, not adherence to supplied maps (which v1 showed twigs cannot beat).

---

## R3. Frame editing (≈ $8)

### R3.1 Task
Input: a **source frame** I_s, plus a **change specification** for one object, as any nonempty subset of:
- **mask**: the object's target segmentation mask (where and what shape it is in the new frame)
- **box**: the object's target box
- **pose**: target 2D keypoints (persons only)
- **text**: a description of the change, e.g. “the dog moves to the left and closer to the camera”

Output: the **target frame** I_t. Everything else should stay as in I_s. Ground truth exists because pairs come from real video.

### R3.2 Data
- **Train:** YouTube-VOS 2019 train (HF mirror `yinloonga/YouTube_VOS_2019`, 9.3 GB). About 3.5k videos, 6 fps frames, per-object masks every frame, 65 classes (person, animals, vehicles…). 200 videos are held out as the in-domain test.
- **Out-of-domain test:** DAVIS 2017 val (30 videos, dense high-quality masks).
- **Pair mining:** (t, t+Δ) with Δ ∈ {1, 2, 3, 4} frames (0.17–0.67 s). Keep a pair if:
  - the target object moved (mask IoU between frames < 0.75, or centroid shift > 3% of the crop);
  - the camera was roughly static (median absolute difference outside both masks < 8/255 after a 64 px downsample);
  - the object is mostly inside the crop.

  The 512 crop is centred on the union of both masks. Target: about 20k train pairs, 300 in-domain test pairs and 150 DAVIS test pairs.
- **Labels per pair:** DC-AE latents for both frames, object masks at 512 (from annotations), boxes, ViTPose keypoints (person class only), and DA-V2 depth for the source.
- **Text of change:** deterministic templates from the mask motion (direction, distance class, scale change → closer/farther, the class name). For the test sets, a Qwen2.5-VL-7B description of the change as well (a harder, free-form text track).
- Precomputation ≈ $1.5 (A10G + CPU).

### R3.3 Model
Backbone: A* (best of R1). Additions:
- **Source conditioning (InstructPix2Pix-style channel concat):** the patch-embedding conv is widened from 32 to 64 input channels. The new 32 channels take the clean source latent, with zero-init weights, so the model starts as exact Sana.
- **Change conditions:** the R1 hint path (target mask, box, pose skeleton rendered at 512 → DC-AE latents) plus the class-embedding path, with visibility and present flags as in v1. Text goes through Gemma as before.
- **LoRA rank 32** (editing needs more capacity than layout control).
- **Masking:** 4M-style random subsets over {mask, box, pose, text}, 10% empty set (source only) for CFG.
- **Dual CFG:** separate scales for the source and the change (`s_src`, `s_chg`), swept on the pilot.
- Training: batch 32, 8k steps, H100 (≈ $2.2 per run).

Variants:
| ID | Description |
|---|---|
| **E0** | source + change (the main editor) |
| **E1** | E0 + a twig predicting the **target object mask and depth**, fed back with late x̂₀ feedback. This is where twigs should matter: with text-only changes, the twig is the model's own *motion plan*. |

### R3.4 Baselines
| Baseline | What it shows |
|---|---|
| **Copy source** (output = I_s) | how much of the target is simply "no change"; any editor must beat it on change adherence |
| **Cut-and-paste** (source object pixels warped into the target mask over the source) | a strong naive geometry baseline with obvious seams/holes |
| **A\* without source** (target conditions only) | value of seeing the source frame |
| **InstructPix2Pix (zero-shot, text-only)** | an off-the-shelf text editor, on the text track |

### R3.5 Evaluation (every metric paired over test pairs)
| Aspect | Metric |
|---|---|
| Target fidelity | LPIPS, PSNR, SSIM vs the GT target frame; DINOv2 cosine |
| **Background preservation** | PSNR/LPIPS outside the union of source and target object masks, vs GT target |
| **Change adherence** | object mask IoU: Mask2Former instance in the generated frame best matching the target mask, same class; centroid error in pixels |
| Pose adherence | PCK@0.1 / OKS (ViTPose on generated vs target keypoints), persons only |
| Text adherence | VLM yes/no “Does image B show image A after: ⟨change⟩?”; CLIP directional similarity |
| **Identity preservation** | DINOv2 cosine between the object crop in I_s and in the generated frame |
| **Consistency/legibility** | the R0.3 suite: VLM legibility and nonexistent objects, unrecognisable area, hallucination, CLIP-IQA, KID vs real target frames |
| **Temporal plausibility** | VLM yes/no “Could B be a frame from the same video, shortly after A?” |

**Success criteria (pre-registered):**
1. E0 beats copy-source on change adherence (mask IoU) with background PSNR within 2 dB of copy-source.
2. E0 beats A\*-without-source on identity preservation and background preservation.
3. E0 passes the consistency gate against real target frames (VLM legibility within 0.3 of real).
4. E1 vs E0 (primary twig question): change adherence on the **text-only** track, at equal legibility.

---

## Run order (critical path) and budget

| Step | What | GPU | Est. $ | Cumulative |
|---|---|---|---|---|
| 1 | R0 code + CPU tests; judge validation | A10G | 0.6 | 24.4 |
| 2 | R0 re-score of v1 outputs (5 variants × 1,500 + ceilings) | H100 | 1.5 | 25.9 |
| 3 | R1 hint preprocessing (15.7k × 3) | A10G | 0.8 | 26.7 |
| 4 | H1 pilot (2k steps, 50 images) | H100 | 1.0 | 27.7 |
| 5 | H1 + H2 full (6k) + eval | H100 | 6.0 | 33.7 |
| 6 | Split-guidance sweep on A* (pilot) | H100 | 0.6 | 34.3 |
| 7 | R3 data: download, pair mining, labels, text | CPU + A10G | 1.5 | 35.8 |
| 8 | E0 pilot (2k steps, 100 pairs) | H100 | 1.0 | 36.8 |
| 9 | E0 + E1 full (8k) | H100 | 4.5 | 41.3 |
| 10 | Edit eval: E0, E1, 4 baselines, both test sets, VLM | H100 | 3.0 | 44.3 |
| 11 | Report page + ledger | CPU | 0.2 | 44.5 |
| – | Contingency | | ≈ 3.5 | **≈ 48** |
| T2 | H3 ControlNet, R2 twig v2, 3 seeds, Sana-1024 (32×32 tokens) | H100 | 7–25 | needs approval |

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| YouTube-VOS mirror incomplete or corrupt | Verify archive integrity before pair mining. Fallback: DAVIS 2017 trainval for training (90 videos) + VIPSeg val for testing. |
| Few static-camera pairs | Relax the threshold and add a global-shift compensation (phase correlation) before measuring background change; report the camera-motion bucket separately. |
| The VLM judge is noisy or flattering | Validation gate (AUROC ≥ 0.85); report its agreement with the CHAIR/unrecognisable-area metrics. |
| Channel-concat editing copies the source and ignores the change | The copy-source baseline exposes it. If adherence ≈ copy, raise `s_chg`, or add the target-mask region loss weight ×2 (pre-registered fallback). |
| Budget overrun | Per-step spend gates; T2 items only with approval. |

## Deliverables
`docs/autoresearch_ledger.md` (every hypothesis, decision and result), `docs/RESULTS_v2.md`, an updated report page with image sheets for both settings, and all code under `twigs/` with tests.
