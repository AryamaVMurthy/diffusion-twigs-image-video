# Wan 2.1 VACE frame editor: plan (R4)

**Goal.** Replace the Sana frame editor's 16×16-token bottleneck with a video prior. Given a frame and a change (target mask / box / pose / text), produce the next frame with the moved object's identity preserved. The image track stays on Sana; Kontext was considered and dropped by the user.

**Compute.** Turing node08, up to **4 × L40S** (raised from 2 on 2026-11-27). One job per GPU, no DDP. Slurm dependencies keep ≤ 4 concurrent jobs.

## Why Wan 2.1 VACE 1.3B

| | Sana editor (E4 + dual) | Wan 2.1 VACE 1.3B |
|---|---|---|
| Autoencoder | f32, 32 ch → 16×16 tokens at 512 px | f8 (×4 temporal), 16 ch, patch 2 → 32×32 tokens per latent frame |
| Prior | text-to-image | text-to-video plus image (joint training): object permanence, motion |
| Change control | added by us (zero-init injections) | native VACE context: per-frame masks plus control pixels (pose / layout / inpaint) |
| Best identity so far | 0.58–0.62 (YT-VOS), 0.53–0.59 (DAVIS); real-frame ceiling 0.85 | to measure |

## Task encoding (same for zero-shot and fine-tuning)

A 5-frame clip at 512×512 is `[source, target, target, target, target]`. Wan's causal VAE gives 2 latent frames: latent 0 = the source alone, latent 1 = the four held copies of the target. The prediction is the **last decoded frame**. YT-VOS frames are 5 raw frames apart, so a held target is the honest choice.

VACE context per frame:

| Frame | video pixels | mask M |
|---|---|---|
| 0 | source | 0 everywhere (kept) |
| 1–4 | source outside R; inside R the **change rendering** below | R |

R = editable region from **supplied** information only, at pixel level: dilated source mask ∪ dilated (target mask if given ∪ target box if given ∪ keypoint box if pose given). With text only, R = a wider dilation of the source mask. This is the same rule as the Sana editor's blend region (`supplied_target_box`).

Change rendering inside R (later in the list wins):

| Supplied | Rendering |
|---|---|
| nothing spatial (text only) | grey (0.5) = "fill this in" |
| box | source object warped into the box (cut-and-paste) |
| mask | source object warped into the mask's bbox, shown only inside the target mask; grey elsewhere in R |
| pose | the keypoint skeleton (VACE's native pose format) drawn over the above |

Text: the change sentence when text is supplied, else an empty prompt. umT5 embeddings are precomputed for the 901 templated texts plus "".

After decoding, pixels outside a feathered R are pasted back from the source. This is the protocol the Sana editors used ("latent+pixel"), so comparisons are like-for-like.

## Stages and gates

| ID | What | GPUs | Gate / readout |
|---|---|---|---|
| W-data | Re-fetch YT-VOS 2019 (pinned mirror) + DAVIS; export 512 px src/tgt PNGs + masks for the 8,188 train pairs using `pairs.json` crops; download Wan VACE 1.3B | CPU job | PNG count = 8,188; a test-pair re-export is pixel-identical to the existing test PNG |
| W0 | **Zero-shot** Wan VACE with the encoding above, YT-VOS test + DAVIS, subsets {mask, box, pose, text, mask+text, all} | 2 | Pipeline sanity; identity vs E4 + dual |
| W1 | **LoRA fine-tune** (rank 32 on self/cross-attn of the main and VACE blocks), flow-matching loss on both latent frames, 10% empty text, random supplied-subset per sample (as the Sana editor), ~3k steps × batch 16 | 1–2 | val loss falls; then eval as W0 |
| W2 | Best of W1 + test-time scales (VACE `conditioning_scale`, text CFG) sweep on YT-VOS test → **confirm on DAVIS only** | 2 | DAVIS: identity and PSNR vs E4 + dual 1.5 (paired), mask IoU not worse by > 0.02 |
| W3 | If W1 wins: longer run / rank 64 / real intermediate frames for DAVIS | 2–4 | DAVIS confirm |

Pre-registered success: on DAVIS, W-best − (E4 + dual 1.5) gives **identity ≥ +0.10** with PSNR vs real frame not lower and mask IoU within 0.02. Everything is scored with the same `Metrics` (DINOv2 identity, PSNR/LPIPS vs real frame, bg PSNR, Mask2Former mask IoU, ViTPose PCK, Qwen2.5-VL judge, CLIP-IQA) and the same paired bootstrap.

## Compute estimate (from the measured Sana editor: 0.84 s/step at batch 32)

| Item | Estimate |
|---|---|
| W-data (download ~20 GB + PNG export) | 1–2 h CPU |
| W0 inference (~25 steps, CFG) | ~4–6 s/image → ~1 h per test set per GPU |
| W1 training (2,048 tokens, 1.3B, LoRA) | ~4–5 s/step at batch 16 → 3k steps ≈ 4 h |
| Whole R4 to a DAVIS verdict | ~20 GPU-hours ≈ 6–8 h wall on 4 GPUs |

## Next steps beyond R4 (ordered)

1. **Source guidance for Wan.** Our biggest Sana win (dual guidance) needs a source-free branch: train W1 with 5% context dropout, then sample with separate source and change scales.
2. **Real intermediate frames** (DAVIS has all frames; YT-VOS "all frames" release) instead of the held target, giving true motion supervision.
3. **Pose-only and text-only localisation.** A twig-style motion plan did not help Sana; with Wan, test a two-stage plan: predict the target mask first, then edit.
4. **Image track:** H6/H7 remain the method. Open item: compositional layout/caption guidance (H9) → full test if the reserve screen wins.
5. **Paper-quality evaluation:** multi-seed (3 seeds) for the final editor; human preference check on 50 DAVIS pairs.
