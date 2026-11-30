# PixelDiT twig+residual vs Sana T-B — unconditional COCO suite (n=200)

Same 200 COCO test ids, per-image seeds, DPM-Solver++ 20 steps, 1000-image KID reference set and scoring code
(twigs/eval/rescore_v2.py, run.sweep_kid) as the published Sana T-B numbers (docs/RESULTS_v2.md §4.1).
PixelDiT sampled at its native 1024 px and downsampled to 512 for scoring (512 px sampling is broken: run 002746f0).
Qwen2.5-VL-7B judge in fp16 on 3×2080 Ti (published: bf16, L40S). Sana numbers are published, not regenerated.
Run: fefe2f42-a43b-4ac4-9378-cf9b72caaafe. Brackets = 95% paired bootstrap CI over image ids.

| Model / arm | Unrecognisable ↓ | VLM legible ↑ | CLIP-IQA ↑ | KID×100 ↓ | Vocabulary |
|---|---|---|---|---|---|
| Sana T-B, no loop (published) | 0.337 | 3.06 | 0.798 | 3.86 | 278 |
| Sana T-B, seg loop 2/6/10 (published) | 0.156 | 3.16 | 0.843 | 2.64 | 179 |
| Sana T-B, presence top-3 (published) | 0.132 | 3.30 | 0.825 | 2.95 | 192 |
| PixelDiT, feedback off | 0.266 [0.215, 0.323] | 2.15 [2.02, 2.29] | 0.581 [0.548, 0.615] | 9.52 ± 0.14 | 135 |
| PixelDiT, twig residual | 0.270 (Δ +0.005 [−0.039, +0.044]) | 2.16 (Δ +0.01 [−0.045, +0.075]) | 0.579 (Δ −0.003 [−0.009, +0.004]) | 9.23 ± 0.13 | 130 |
| PixelDiT, shuffled layout | 0.269 (Δ +0.004 [−0.039, +0.042]) | 2.16 (Δ +0.01 [−0.045, +0.07]) | 0.578 (Δ −0.004 [−0.010, +0.003]) | 9.23 ± 0.13 | 129 |

Findings: (1) the residual twig loop has no measurable effect on generated images (all paired CIs include 0;
the small KID change is identical for the shuffled control, so it is not layout-driven). (2) Frozen PixelDiT with an
empty prompt is a weaker unconditional COCO generator than LoRA-tuned Sana T-B on 4 of 5 metrics
(less unrecognisable area, but lower legibility/IQA, 2.5× higher KID, half the vocabulary). Sana's twig loops gain
via the text pathway (class-list self-prompting); the PixelDiT residual route does not transfer that gain.

## Twig self-prompting on PixelDiT at 1024 px (run 37fe0d26, presence twig 3000 steps)

Presence twig reads PixelDiT's last patch-block features; at steps 6/10/14 its class list is fed back as a prompt
(CFG 3 vs empty), the Sana T-B presence-loop mechanism. Same suite, ids, seeds, sampler. Δ = paired vs no loop.

| Arm | Unrecognisable ↓ | VLM legible ↑ | CLIP-IQA ↑ | KID×100 ↓ | Vocab |
|---|---|---|---|---|---|
| no loop | 0.267 | 2.16 | 0.581 | 9.52 | 132 |
| **twig loop, sampled read** | 0.286 (Δ +0.019 [−0.053, +0.093]) | **2.67 (Δ +0.51 [+0.38, +0.64])** | **0.757 (Δ +0.176 [+0.144, +0.208])** | **8.92** | 178 |
| twig loop, threshold 0.5 | 0.233 (Δ −0.034 [−0.104, +0.036]) | 2.46 (Δ +0.30 [+0.18, +0.43]) | 0.706 (Δ +0.125) | 9.31 | 154 |
| twig loop, top-3 | 0.225 (Δ −0.041 [−0.110, +0.026]) | 2.45 (Δ +0.29 [+0.17, +0.42]) | 0.705 (Δ +0.123) | 9.38 | 148 |
| shuffled list (control) | 0.279 | 2.60 (Δ +0.44) | 0.738 (Δ +0.157) | 9.07 | 192 |
| oracle GT list (ceiling) | 0.325 | 2.38 (Δ +0.22) | 0.723 (Δ +0.141) | **7.87** | 200 |

Twig's own list vs shuffled list (paired): sampled read legible +0.07 [−0.045, +0.185], IQA +0.019 [−0.006, +0.045],
unrecognisable +0.007 [−0.058, +0.071], KID 8.92 vs 9.07 — not significant. Threshold/top-3 reads are *worse* than
shuffled on legibility (−0.14, −0.15, CIs exclude 0) but better on unrecognisable area (−0.045, −0.053, CIs touch 0).
Reading: the closed loop lifts PixelDiT a lot (legibility +0.51, IQA +0.18, KID −0.6, vocabulary +35%), but on these
per-image metrics most of the lift comes from prompting with *any* coherent COCO class list; the content-specific part
is not yet resolved with a 3000-step twig (Sana's best twig used 15000 steps).

## Trained PixelDiT T-B (Modal: LoRA r8 + seg/depth/presence twigs, 8k updates) vs Sana T-B

Run ac4c03e4 (generation 9dd955b5, training 712e101e). PixelDiT sampled at 512 px (training resolution), DPM-Solver++ 20 steps,
twig loop at steps 6/10/14, CFG 3. **First 100 frozen test ids** (user call, to save time); Sana = published numbers on all 200 ids.
KID refs, Mask2Former, CLIP-IQA and Qwen judge identical to the Sana numbers (Qwen fp16 here vs bf16 published).
Brackets = 95% paired bootstrap CI.

| Arm | KID×100 ↓ | Legibility ↑ | CLIP-IQA ↑ | Unrecognisable ↓ | Vocabulary ↑ |
|---|---|---|---|---|---|
| **Sana T-B no loop** (200) | 3.86 | 3.06 | 0.798 | 0.337 | 278 |
| **Sana T-B seg loop 2/6/10** (200) | **2.64** | 3.16 | **0.843** | 0.156 | 179 |
| **Sana T-B presence top-3** (200) | 2.95 | **3.295** | 0.825 | **0.132** | 192 |
| PixelDiT T-B no loop | 6.06 ± 0.55 | 2.87 [2.78, 2.96] | 0.744 | 0.287 | 134 |
| PixelDiT T-B presence sample | 4.49 ± 0.54 | 3.13 [3.03, 3.23] | 0.823 | 0.259 | 159 |
| PixelDiT T-B presence top-3 | 4.19 ± 0.44 | 3.05 [2.95, 3.15] | 0.800 | 0.231 | 127 |
| PixelDiT T-B seg-derived loop | 4.91 ± 0.54 | 3.04 [2.96, 3.12] | 0.825 | 0.271 | 145 |
| PixelDiT T-B shuffled list (control) | 5.77 ± 0.61 | 3.06 [2.97, 3.15] | 0.839 | 0.255 | 146 |
| PixelDiT T-B oracle list | 4.51 ± 0.58 | 3.06 [2.96, 3.16] | 0.797 | 0.312 | 178 |

Loop vs no loop (paired, PixelDiT): presence sample legibility +0.26 [0.14, 0.38], CLIP-IQA +0.079 [0.046, 0.115];
all loop arms improve legibility and IQA significantly. Twig vs shuffled: KID 4.49 vs 5.77 (twig content helps realism),
legibility/IQA not distinguishable from shuffled. "Seg-derived" = per-class max softmax of the seg twig used as presence
probabilities (not Sana's exact seg loop).
