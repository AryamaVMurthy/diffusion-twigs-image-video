# Autoresearch v2: results

Plan: [plans/2026-11-27-autoresearch-v2.md](plans/2026-11-27-autoresearch-v2.md). Every hypothesis was pre-registered in [autoresearch_ledger.md](autoresearch_ledger.md) before its run. Compute: Modal (stopped at $44.6, under the $50 cap), then the IIIT Turing cluster (node08, at most 2 × L40S).

## 1. Evaluation suite v2 (what "better" means now)

Every image is scored on adherence to the supplied conditions **and** on consistency/legibility:

| Check | Definition |
|---|---|
| mIoU vs COCO GT / vs same segmenter / grid @16 & @64 | Mask2Former on the generated image vs the reference map. The same-segmenter view compares against Mask2Former run on the original photo, which cancels evaluator bias. The grid views measure layout at the resolution the model saw. |
| Class-agnostic IoU | Best-IoU of each reference region with any predicted region, ignoring class: geometry without semantics |
| **Hallucinated area** | Fraction of the image covered by classes that are in neither the reference map nor the caption |
| **VLM legibility** | Qwen2.5-VL-7B judge, JSON output: legible 1–5 and "nonexistent objects". Validated before use: AUROC 0.981 between real and corrupted images. |
| Unrecognisable area, CLIP-IQA, KID | Low-confidence segmentation pixels; no-reference quality; realism |

On v1's baseline A this suite showed that the main failure was **class identity** (class-agnostic IoU 0.71 vs class mIoU 0.32) and **hallucination**: 26% of the image covered by classes in neither the scene nor the caption, against 9% for real photos.

## 2. Image setting: method search

All variants share A's recipe: frozen Sana-0.6B, rank-8 LoRA, batch 32, 6k steps, the same 15k COCO images, seeds, masks and sampler (DPM-Solver++ 20 steps, CFG 3). Exactly one idea is added per step.

| ID | Method | Idea | Pilot verdict (50 images × 7 subsets, paired vs A) |
|---|---|---|---|
| H2 | **High-res hints + class embeddings** | Seg, depth and boxes rendered at 512 px and encoded by the frozen DC-AE (32 channels of full-resolution detail per token); per-pixel learned class embeddings with explicit void/unknown ids | mIoU +0.025\*, box +0.040\*, depth ρ +0.049\*; legibility unchanged |
| H2r32 | H2 with LoRA rank 32 | More capacity | No adherence gain; legibility −0.07\* → **rank is not the bottleneck** |
| H3 | H2 + ControlNet-style branch | Trainable copy of 7 blocks reading the conditions | Best val loss, but class mIoU n.s.; nonexistent objects ↑ |
| H4 | H2 + **class-list prompts** | When no caption is given, a prompt listing the classes in the *supplied* seg/box map ("a photo containing: bed, person, lamp") is fed through Sana's own text pathway | mIoU +0.068\*, box +0.087\*, hallucinated area −8.8 pts\*; seg-only mIoU 0.27→0.45, box-only recall 0.14→0.30 |
| H5 | H3 + H4 | Capacity + class routing | Box +0.141\*, depth best; **CLIP −0.62\*** |
| **H6** | H4 + class-list keys **appended to the caption** | Cross-attention over keys is order-free, so caption tokens ⊕ class-list tokens form one key set | **mIoU +0.079\* (+24%), box +0.117\* (+40%), depth ρ +0.042\*, hallucinated area −8.4 pts\*, CLIP and legibility unchanged** |

The class-list prompt adds no information beyond the supplied maps; it routes the class identity the model already received through the pathway Sana understands best. Higher LoRA rank and extra branch capacity did not help, so representation, not capacity, was the bottleneck.

### Confirmed on the full test split

200 untouched test images × all 15 condition subsets = 3,000 outputs per variant. Paired bootstrap over image IDs; \* = 95% CI excludes 0.

| Metric | A (v1 best) | H4 | H5 | **H6** | **H6 − A** |
|---|---|---|---|---|---|
| mIoU (vs COCO GT) | 0.352 | 0.452 | 0.436 | **0.481** | **+0.129\* (+37%)** |
| mIoU (same segmenter) | 0.315 | 0.404 | 0.399 | **0.423** | +0.108\* |
| pixel accuracy | 0.706 | 0.759 | 0.744 | **0.772** | +0.066\* |
| box recall @0.5 | 0.289 | 0.388 | **0.403** | 0.394 | **+0.105\* (+36%)** |
| depth RMSE ↓ | 0.103 | 0.092 | **0.089** | 0.095 | −0.007\* |
| CLIPScore | **25.28** | 25.21 | 24.84 | 24.99 | −0.29\* |
| **hallucinated area** ↓ | 26.6% | 20.9% | 21.2% | **20.0%** | **−6.6 pts\* (−25%)** |
| unrecognisable area ↓ | 15.9% | 14.2% | 14.4% | 14.4% | −1.5 pts\* |
| **VLM legible** ↑ | 3.62 | 3.65 | **3.67** | **3.67** | **+0.05\*** |

H6 closes 57% of the gap between A and the real-photo ceiling on segmentation (mIoU 0.58), and does so while becoming **more** consistent (less hallucinated content, fewer unrecognisable regions, higher VLM legibility). H4 is the alternative when caption fidelity matters most: most of the gain with no significant CLIP cost.

### Later attempts that did not beat H6

| ID | Idea | Outcome |
|---|---|---|
| H7 | H6 trained 2× longer (6k→12k, exact resume) | Pilot (50 images): mIoU +0.040\*. **Full test (200 × 15): mIoU +0.003 (n.s.)**. Only small gains: depth RMSE −0.004\*, class-agnostic IoU +0.009\*, CLIP-IQA +0.013\*. The pilot over-estimated. |
| H8 | 20k steps | Full test vs H6: box recall +0.016\*, hallucination −1.2 pts\*, but VLM legibility −0.050\*. Plateau. |
| H9 | Compositional guidance: separate scales for layout (conditions + class list) and caption | Screened on 150 unused *reserve* images: every setting worse than plain CFG 3 (CLIP −0.5…−1.1\*, legibility −0.03…−0.16\*, mIoU n.s./↓). Layout adherence is already saturated at joint CFG 3. |

Lesson for the protocol: 50-image pilots can mislead on small effects, so later screens use the 440-image reserve split.

Qualitatively (sheet: [results/v2/H4_vs_A.jpg](results/v2/H4_vs_A.jpg)), with only a segmentation map or boxes, A and H2 produce melted, non-existent creatures where the map says "teddy bear", a leaping girl where the boxes say "horse + people", and a food bowl for a teddy bear. H4 renders the intended objects.

## 3. Frame editing

**Task.** Given a frame and *only* a description of the change (the moved object's new mask, box, pose keypoints, or a sentence such as "the fish moves to the left and away from the camera", alone or in combination), produce the next frame. Data: static-camera pairs mined from YouTube-VOS 2019 (train; 113 test pairs from held-out videos) and DAVIS 2017 (96 pairs, **never used for training or for choosing any setting**). Model: frozen Sana-0.6B + rank-32 LoRA, the source latent fed in, change conditions injected like the image setting, 8k steps.

**Metrics.** Mask IoU (Mask2Former region of the generated frame vs the true target mask); DINOv2 **identity** (moved-object crop vs source-object crop); PSNR / LPIPS vs the **real next frame**; background PSNR outside the change region; VLM change-done / legibility; CLIP-IQA. Baselines: copy the source frame, cut-and-paste the object into the target box, VAE round-trip of the source, and an **oracle** row that scores the real next frame itself. The oracle gives each metric's real ceiling: identity 0.85 (not copy-source's 0.90, which is inflated because small motions leave the object inside the target box) and mask IoU 0.56 on YT-VOS / 0.60 on DAVIS (segmenter limit).

### Method search

| ID | Change | Verdict |
|---|---|---|
| E0 | Source latent concatenated on channels | Moves objects (mask IoU 0.58 vs copy 0.42) but regenerates the scene: background −2.5 dB vs copy |
| E0b | + region-constrained sampling (latent blend outside the dilated source∪target region + feathered pixel paste-back) | Background within 0.7 dB of copy; LPIPS 0.29→0.23; legibility 3.54→3.79 |
| E2 | Source as separate tokens only | Worse (val 0.642 vs 0.570 at 4k), slower; stopped |
| E4 | Source as channels **and** tokens | Modest: box-only identity +0.11✓, text-only legibility +0.12✓; mask/all neutral |
| E7 | Warp-anchored sampling (clamp the warped object's tokens through the coarse steps) | Identity +0.09✓ but background −0.1…−0.3 dB✗ |
| **E6** | **Dual source/change guidance** `u(∅,∅) + s_src·[u(src,∅) − u(∅,∅)] + s_c·[v(src,c) − u(src,∅)]` | **Large gain, no retraining** (below) |
| E6b | Scale frontier | s_src 1.5 keeps mask IoU; 2.0 buys more identity for −0.03 mask IoU; 3.0 over-copies (mask IoU 0.48) |
| E5 | E4 + target-mask twig (motion plan) driving the region | Neutral with dual guidance: PSNR +0.05…+0.17✓, identity −0.01…−0.04; does not localise vague text changes |
| E8 | E4 trained 2× longer (16k) | Small trade under the same guidance: PSNR +0.05…+0.14✓, mask IoU +0.02, identity −0.01…−0.07 |

Inspection showed why E4 was stuck: structure was right (mask IoU already at the oracle ceiling) but appearance was regenerated. A 512 px frame is only 16×16 tokens for Sana's f32 autoencoder, so the spotted dolphin lost its spots, the green fish turned yellow and the man lost his glasses. Joint CFG pushes away from "no source, no change" as one direction, so a stronger change signal also dilutes the source. Separating the two directions restores appearance. It works only because training already dropped the source 5% of the time, giving a valid source-free branch.

### Results (all-conditions subset; text-only in the right half)

| | YT-VOS mask IoU | identity | PSNR vs real | legible | text-only: identity | PSNR | legible |
|---|---|---|---|---|---|---|---|
| copy source | 0.415 | 0.90\* | 19.24 | – | 0.90\* | 19.24 | – |
| cut & paste (given true box) | 0.451 | 0.87 | 19.40 | – | – | – | – |
| real next frame (oracle) | 0.562 | 0.85 | ∞ | – | 0.85 | ∞ | – |
| E0 | 0.578 | 0.450 | 18.61 | 3.54 | 0.380 | 17.43 | 3.13 |
| E0b (E0 + blend) | 0.579 | 0.468 | 19.52 | 3.79 | 0.386 | 18.11 | 3.50 |
| E4 + blend | 0.575 | 0.484 | 19.41 | 3.82 | 0.423 | 18.08 | 3.63 |
| **E4 + blend + dual 1.5** | **0.574** | **0.578** | **19.63** | **3.84** | 0.628 | 18.59 | 3.85 |
| E4 + blend + dual 2.0 | 0.547 | 0.624 | 19.65 | 3.83 | **0.711** | **18.71** | **3.90** |

\* inflated: the object is mostly still inside the target box.

**Held-out confirmation on DAVIS (96 pairs), paired bootstrap, ✓ = 95% CI excludes 0 in the good direction:**

| E4 + dual 1.5 minus … | mask IoU | identity | PSNR vs real frame | LPIPS | background PSNR | text-only legible |
|---|---|---|---|---|---|---|
| E0b (first working editor) | −0.013 (n.s.) | **+0.134✓** | **+0.16✓** | −0.009✓ | +0.24✓ | **+0.81✓** |
| E4 + blend (same weights, joint CFG) | −0.016 (n.s.) | **+0.077✓** | **+0.18✓** | −0.007✓ | +0.20✓ | +0.24✓ |
| copy source | **+0.167✓** | – | **+0.41✓** | | | |

On box-only and text-only changes the DAVIS gains over E0b are larger: identity +0.31✓ / +0.33✓, PSNR +0.55✓ / +0.70✓, text-only mask IoU +0.084✓. The one pre-registered miss: on the mask-only subset, mask IoU is −0.021 vs E4 + blend, just past the 0.02 margin. Use s_src 1.5 when a mask is supplied and 2.0 otherwise.

Qualitative sheet: [results/v2/edit_dual_guidance.jpg](results/v2/edit_dual_guidance.jpg).

**What still fails.** Large deformations (a cow turning its head) and burnt-in text (subtitles), both limited by the 16×16-token latent. Text-only changes are the hardest: the editor beats E0b clearly, but its mask IoU (0.38–0.40) only matches copy-source, because "moves slightly" does not say where. Identity (0.58–0.62) is still below the real-frame ceiling (0.85).

## 4. Diffusion Twigs, end to end (R5)

Plan: [plans/2026-11-27-twigs-integration.md](plans/2026-11-27-twigs-integration.md). Theory: [twigs_theory.md](twigs_theory.md), [twigs_theory_ext.md](twigs_theory_ext.md), [twigs_theory_r5b.md](twigs_theory_r5b.md). Bounding boxes are removed everywhere. Image inputs are text, segmentation and depth; video inputs are text, mask and pose. Every row is in [autoresearch_ledger.md](autoresearch_ledger.md) (R5-*). Main claims are on the held-out **test** split, with a shuffled-twig content control.

**What was adapted from the paper.** Diffusion Twigs (Mercatali et al., NeurIPS 2024) has three parts:
- a trunk process with stem ("twig") processes for properties;
- one joint score trained with a single loss;
- **loop guidance**, which reads the stems from the current joint state and feeds them back.

Our trunk is the frozen Sana-0.6B + LoRA (T-B: seg and depth twigs, stop-gradient) or the Wan VACE editor W1. Our stems are a segmentation twig, a class-presence "property" twig (BCE head on frozen trunk features) and a video silhouette twig.

| Twigs idea | Adaptation | Held-out result |
|---|---|---|
| Continuous co-evolving loop | Noisy stem states injected at blocks 0/9/18; loop scale w | No effect: shuffled = true stems; w=1 hurts CLIP (−0.67✗) |
| Loop guidance, discrete | **Class-list loop**: twig x̂₀ → class words → text pathway at 3 sampling steps, caption-free rows only | **Unconditional: works** (below); depth-only: small; with a caption it hurts, even with the oracle list |
| Stems = properties | **Presence twig**, read top-3 or Bernoulli-sampled | Best legibility (top-3) |
| Stem posterior | **Sampled reads** instead of argmax | Keeps diversity; best KID |
| Route the stem into the strongest pathway | Twig layout → seg condition (T-R), + loop-aware training (T-L) | Neutral, as Prop. 3 predicts |
| Loop guidance for video | Silhouette twig fed back as a supplied mask, in-trajectory | No effect at any step, even with the oracle mask |
| Outer loop (one Gibbs step, theory H) | **Two-pass restart** with a skeleton-aware high-noise twig (V-P) | **Works**: mask IoU +0.041✓ to +0.054✓, PSNR +0.6✓, identity +0.03✓ |

### 4.1 Images: twig self-prompting (unconditional, test split, n=200)

| Variant (paired vs T-B) | unrecognisable area | legible (1–5) | CLIP-IQA | KID ×100 | object vocabulary |
|---|---|---|---|---|---|
| T-B, no loop | 0.337 | 3.06 | 0.798 | 3.86 | 278 |
| shuffled list (control) | −0.194✓ | +0.05 | +0.045✓ | 3.80 | 166 |
| **twig loop, sampled seg read, steps 2/6/10** | −0.181✓ | +0.10✓ | +0.045✓ | **2.64** | 179 |
| twig loop, sampled seg read, steps 6/10/14 | −0.103✓ | +0.07 | +0.026✓ | 3.11 | 214 |
| **twig loop, top-3 presence read** | −0.205✓ | **+0.235✓** | +0.027✓ | 2.95† | 192 |
| top-3 shuffled (control) | −0.148✓ | +0.120✓ | +0.021 | 4.36† | 190 |

† KID pooled over unconditional + depth-only (n=400), T-B = 3.70 in that pool.

Reading the table:
- **Legibility.** Prompting with any coherent short list makes the model commit to objects, so the shuffled control gets part of the unrecognisable-area gain.
- **Realism (KID).** Only the twig's *own* list improves it; a foreign list fights the trunk's sketch.
- **Diversity.** The argmax early read collapsed it (vocabulary 103, 17% sky-only images on reserve). The sampled read avoids this (theory G1–G3).

Sheets: [results/r5/sheet_test_uncond.jpg](results/r5/sheet_test_uncond.jpg) and [results/r5/sheet_test_depth.jpg](results/r5/sheet_test_depth.jpg). Both use 10 random test images (seeded), not hand-picked.

**Depth-only (test, n=200).** The reserve-split CLIP gain (+0.4) did not replicate: it was winner's curse from choosing among 8 variants. What held:
- Seg twig: unrecognisable −0.030✓, KID 5.05 → 4.60.
- Presence twig: IQA +0.023✓, KID 5.05 → 4.31.
- Shuffled lists: CLIP −0.38✗ / −0.76✗.
- Oracle list (the ceiling): CLIP +1.31✓, hallucination −0.121✓, KID 3.45.

The gap to the oracle is the twig's recall of salient objects (theory F1).

**Fix: a better-trained presence twig (R5-P2).** The same head trained 15k instead of 2k steps raises recall on depth rows from 0.37 to 0.51 at threshold 0.7. Test split (n=200), with per-subset KID, sampled read pre-registered as primary:

| Variant (paired vs T-B) | CLIP | unrecognisable | legible | CLIP-IQA | KID ×100 |
|---|---|---|---|---|---|
| depth-only, T-B | 20.33 | 0.252 | 3.31 | 0.783 | 5.05 |
| depth-only, **twig loop (sampled)** | **+0.355✓** | −0.022 | +0.035 | +0.023✓ | **3.91** |
| depth-only, twig loop (thr .5) | +0.168 | −0.035✓ | +0.055 | +0.022✓ | 3.72 |
| depth-only, shuffled (control) | −0.715✗ | +0.016 | −0.120✗ | −0.014 | 5.88 |
| depth-only, oracle list (ceiling) | +1.310✓ | −0.027 | +0.150✓ | +0.043✓ | 3.45 |
| unconditional, T-B | – | 0.337 | 3.06 | 0.798 | 3.86 |
| unconditional, **twig loop (thr .5)** | – | **−0.207✓** | **+0.355✓** | +0.027✓ | **1.63** |
| unconditional, twig loop (sampled) | – | −0.081✓ | +0.400✓ | +0.065✓ | 2.68 |
| unconditional, shuffled (control) | – | −0.052✓ | +0.300✓ | +0.052✓ | 3.36 |

With the better twig, the depth-only gain now replicates on held-out images, and the unconditional KID falls from 3.86 to 1.63. The shuffled control (3.36) shows the twig's own list is what makes samples realistic. Diversity: vocabulary 278 → 255 (sampled) / 208 (thr .5). The share of images with a person rises 0.14 → 0.33; real COCO, judged on the oracle-list images, is 0.23.

### 4.2 Video: the silhouette twig must act from step 0

In-trajectory feedback of the twig's silhouette as a supplied mask (steps 4/8 or 10/14) changes nothing. Even the **true** mask fed in mid-trajectory gives only +0.011 to +0.015 mask IoU. The editor commits to "move vs stay" in the first few of 25 steps (theory H4).

**Two-pass restart.** Pass 1 reads the twig; pass 2 re-samples from the same noise with the silhouette supplied as a mask from step 0. With the true silhouette:

| Restart with true silhouette | Mask IoU | PSNR |
|---|---|---|
| Text | +0.171✓ | +2.03✓ |
| Pose | +0.114✓ | +1.38✓ |

That is inside the predicted +0.10 to +0.16. A shifted silhouette gives −0.094✗. The original twig (read at step 20) gives about 0, because it echoes pass 1, exactly as predicted. Diagnosis: that twig was trained on x̂₀ of the noised *true* target, so at low noise it copies the target out of x̂₀; on rollouts it copies the editor's failed output.

**V-P twig.** It adds the rendered pose skeleton, is trained only at t ∈ [0.8, 1] so x̂₀ cannot leak the target, and is read at step 1 with an early exit (total cost ≈ 1.1 sampling passes). Validation IoU is 0.67 (pose) vs 0.48 for "stay"; without the skeleton it is 0.62.

| V-P restart, paired vs W1 + dual (YouTube-VOS) | mask IoU | PSNR | bg PSNR | LPIPS | identity | other |
|---|---|---|---|---|---|---|
| pose+text (n=113) | **+0.041✓** | +0.59✓ | +0.65✓ | −0.022✓ | +0.027✓ | |
| pose (n=27) | +0.021 | +0.52✓ | +0.28✓ | −0.018✓ | +0.030✓ | |
| text (n=114) | **+0.054✓** | +0.60✓ | +0.61✓ | −0.021✓ | +0.033✓ | VLM change_done −0.062✗ |
| shifted silhouette (pose+text / text) | −0.084✗ / −0.084✗ | −0.91✗ / −0.96✗ | | | −0.106✗ / −0.112✗ | |

Caveat on text: the twig's silhouette is close to "stay" (rollout IoU 0.59), and the VLM judge sees fewer completed changes. Part of the text gain may therefore come from a more conservative edit that matches the mostly small real motions.

**Ablation (pose+text).** High-noise training without the skeleton (V-H) gives mask IoU +0.036✓ and PSNR +0.56✓, so the no-leak training is the main factor; the skeleton adds pose accuracy. The final V-P checkpoint (step 1500) gives **mask IoU +0.048✓, PSNR +0.63✓, bg PSNR +0.74✓, identity +0.033✓, pose PCK +0.054✓**.

**Text caveat, checked.** The same VLM judge on the *real* next frames says 'change done' for 0.973 (YT-VOS) and 0.927 (DAVIS). The rates are W1 0.947 / 0.760 and twig restart 0.885 / 0.771. So on YT-VOS text the restart does under-apply some edits, and on DAVIS it does not. A **gated restart** (restart only when the twig's silhouette differs from 'stay', IoU < 0.85; 52% of rows) keeps mask IoU +0.026✓, PSNR +0.20✓ and legibility +0.044✓, with change_done −0.018 (n.s.). The gate is a dial between fidelity and edit strength.

**Held-out DAVIS (unseen videos, text edits, n=96).** mask IoU +0.021✓, PSNR +0.32✓, bg PSNR +0.41✓, LPIPS −0.009✓, identity +0.027✓, DINO full +0.014✓, and VLM change_done +0.010, with no drop here.

Sheet: [results/r5/sheet_video_vp.jpg](results/r5/sheet_video_vp.jpg) (8 random pose+text pairs).

**V-T: the twig reads the edit text, and its read is extrapolated away from "stay".** This is the recommended video twig.
- **What changes.** The V-P twig adds a zero-initialised FiLM from the pooled umT5 edit text (1000 steps; validation text IoU 0.651 vs 0.629 for V-P and 0.592 for "stay").
- **Gating evaluated post hoc.** Sampling is deterministic per pair, so a gated restart can be computed exactly from the always-restart run plus the W1 run. `scripts/posthoc_gate.py` reproduces the real V-P gate-.85 run bit for bit.
- **First result.** Mask IoU is the best of any video twig: YT-VOS text +0.065✓, DAVIS +0.042✓. Identity, PSNR and pose PCK are all ✓, and the shifted control gives −0.082✗.
- **But the judge's "change done" still dropped** (YT 0.894 vs 0.947, DAVIS 0.656 vs 0.760). The restart with the *true* silhouette keeps 0.947, and twig IoU does not separate the flipped pairs. The cause is the read, not the restart.
- **Why the read hedges.** Thresholding the twig's probabilities at ½ collapses onto the source silhouette whenever the twig is unsure whether the object moves. The read's stay-IoU is 0.78, against 0.59 for real targets.
- **Theory H5.** The extrapolated read 1[p + λ(p − source) > ½], i.e. CFG on the twig with "stay" as the null prediction, is the Bayes read under a cost ratio of 1+2λ that favours change.
- **Pre-registration.** Before the runs we predicted that change_done rises and mask IoU stays positive. The selection rule (highest YT IoU whose change_done is not significantly below W1, confirmed on DAVIS) was also fixed in advance.

| V-T restart, paired vs W1 + dual | read stay-IoU | mask IoU | PSNR | identity | pose PCK | change_done (W1 / real) |
|---|---|---|---|---|---|---|
| YT text, λ=0 (plain read) | 0.778 | +0.065✓ | +0.75✓ | +0.045✓ | +0.166✓ | 0.894✗ (0.947 / 0.973) |
| **YT text, λ=0.5 (selected)** | 0.722 | **+0.059✓** | +0.59✓ | +0.025✓ | +0.162✓ | **0.912, n.s.** |
| YT text, λ=1 | 0.685 | +0.055✓ | +0.55✓ | +0.025✓ | +0.146✓ | 0.903, n.s. |
| DAVIS text, λ=0 | 0.759 | +0.042✓ | +0.43✓ | +0.040✓ | | 0.656✗ (0.760 / 0.927) |
| **DAVIS text, λ=0.5 (confirmation)** | 0.700 | **+0.038✓** | +0.38✓ | +0.038✓ | | **0.708, n.s.** |
| DAVIS text, λ=1 | 0.658 | +0.044✓ | +0.37✓ | +0.028✓ | | 0.740, n.s. |
| **YT pose+text, λ=0.5** (n=113) | | **+0.050✓** | +0.59✓ | +0.020✓ | +0.046✓ | |
| **YT pose, λ=0.5** (n=27) | | **+0.045✓** | +0.35✓ | +0.016✓ | +0.043 | |
| gate .85, λ=0 (YT / DAVIS) | | +0.042✓ / +0.038✓ | +0.39✓ / +0.37✓ | +0.036✓ / +0.034✓ | +0.133✓ / | 0.912 / 0.688, n.s. |

The prediction held on both datasets. The extrapolated read keeps every fidelity gain, and change_done is no longer significantly below W1. No λ lifts change_done *above* W1, so the remaining gap is not in the read. The same twig and λ also match or beat V-P on the pose subsets (pose+text +0.050✓ vs +0.048✓; pose +0.045✓ vs +0.021). One text-reading twig with an extrapolated read therefore covers all three video settings.

**Where the remaining change-done gap comes from.**
- **Late mask: not the cause.** Releasing the mask after step 4 or step 8 of pass 2 (R5-VTR) does not raise change done (0.885 / 0.912).
- **Read bias: removed, gap stays.** A label-free rule matches the read's stay rate to the validation stay rate (0.592) and picks λ=3 (R5-VTX2, pre-registered). Change done still plateaus at 0.90–0.91 on YT for every λ ≥ 0.5. At λ=3: YT mask IoU +0.056✓, change done 0.903; DAVIS +0.041✓, 0.740 (n.s.).
- **YT: W1 scores "done" on failed edits.** The YT flips sit in pairs where *both* methods miss the object (IoU < 0.2 for both, n=30: 0.933 → 0.833). On the other 83 pairs it is 0.952 vs 0.940. On those failed pairs, W1's "done" comes from destructive changes (an erased bucket, a cropped deer).
- **Counting only edits that land (post hoc).** Score an edit as a success only if the judge says done *and* mask IoU ≥ 0.3. Then the twig beats W1 on YT for every λ: +0.106✓ at λ=0, +0.088✓ at λ=0.5, +0.044 at λ=3. On held-out DAVIS the gain grows with λ: +0.062 at λ=0.5, +0.104✓ at λ=1, **+0.125✓ at λ=3**.
- **Still open.** DAVIS's raw gap sits on pairs that can be localised. With McNemar tests it is not significant at any λ (λ=0.5: 14 vs 9 flips, p=0.41).

**Closing the gap: twig restart + motion guidance (R5-VTM, pre-registered).** W1's motion guidance (move_cfg=1, which pushes away from a "stay" context) raises the amount of visible change but lowers mask IoU. The twig does the opposite. Combining them, the twig decides *where* the object goes and the guidance decides *how much* it changes.

| vs W1 + dual | YT mask IoU | YT change done (W1 0.947) | DAVIS mask IoU | DAVIS change done (W1 0.760) |
|---|---|---|---|---|
| λ=0.5 + motion guidance (primary) | +0.055✓ | 0.920 | +0.032✓ | 0.750 |
| **λ=3 + motion guidance** (λ from the label-free rule) | **+0.038✓** | **0.947** | **+0.039✓** | **0.823** |
| motion guidance alone (W1+mv) | −0.046 | 0.938 | −0.043 | 0.792 |

- **The primary arm narrowly misses** the pre-registered "change done ≥ W1" bar, by −0.027 and −0.010 (both n.s.).
- **λ=3 + motion guidance meets it on both datasets.** Against W1 it gives a significant mask IoU gain, with change done equal to W1 on YT and higher on DAVIS. PSNR and identity are neutral.
- **Against motion guidance alone,** the twig adds YT mask IoU +0.084✓ and PSNR +0.75✓, and DAVIS +0.082✓, PSNR +0.57✓ and identity +0.039✓, with change done equal or higher.
- **Fresh-noise replicate (R5-VTM-REP, pre-registered): pass on both datasets.** With new noise for both arms: YT mask IoU +0.036✓, change done 0.965 vs 0.938, identity −0.020✗; DAVIS mask IoU +0.047✓, PSNR +0.18✓, change done 0.833 vs 0.771.
- **Twig-gated motion guidance (R5-VTG).** The twig's own read picks the arm per clip: λ=3 + motion guidance where it predicts a move (stay-IoU < 0.85), λ=0.5 otherwise. YT: mask IoU +0.051✓, pose PCK +0.103✓, identity −0.002, change done 0.938 vs 0.947. DAVIS: +0.037✓, change done 0.802 vs 0.760. This is the best trade-off so far: no identity cost and change done at parity. It was evaluated exactly from existing same-noise runs and is not yet confirmed on fresh noise.
- **Fresh-noise confirmation of the gated policy (R5-VTG-REP, pre-registered): pass.** YT text: mask IoU +0.036✓, PSNR +0.26✓, LPIPS ✓, identity +0.008, change done 0.947 vs 0.938. DAVIS text: mask IoU +0.044✓, PSNR +0.25✓, LPIPS ✓, identity +0.019, change done 0.781 vs 0.771. Pose+text: mask IoU +0.045✓, PSNR +0.24✓.
- **Recommendation: the twig-gated policy.** The twig reads pass 1; if it predicts a move, restart with λ=3 + motion guidance, otherwise with λ=0.5. It is the only video setting that improves localisation and fidelity with no loss in edit strength or identity, and it holds on fresh noise and on unseen videos.

Sheet (seeded random, not selected): [results/r5/sheet_video_vtx.jpg](results/r5/sheet_video_vtx.jpg). Outcomes are mixed: DAVIS dogs-jump goes from mask IoU 0.11 to 0.59, a YT motorbike keeps its real scale where W1 shrinks it, and a cow edit gets worse (0.36 → 0.12).

### 4.3 Theory that predicted the outcomes

Each result below was stated before or alongside the experiments:
- **Supplied stem is redundant (Props 1, 3).** Δ̂(t) ≈ 0 where seg is given; routing neutral.
- **Stem information peaks at intermediate noise (Prop. 2).** Measured at t ≈ 0.65–0.8.
- **Argmax reads collapse diversity, sampled reads are exact (G1–G3).**
- **Set-conditioning error is linear in wrong and missed classes (F1).** About 0.07 CLIP per wrong class, consistent across the two shuffled controls.
- **The video outer loop is one Gibbs step that helps iff 0.89 × twig IoU > pass-1 IoU (H2).** Oracle-restart size, shifted-control sign and the late-twig null were all predicted before the screen.
