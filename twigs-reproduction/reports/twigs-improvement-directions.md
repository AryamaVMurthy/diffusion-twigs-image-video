# Improving Diffusion Twigs: literature review and candidate directions
2026-12-01. No experiments run. Timings are projected from our own run 52c9f810 unless stated.

## Measured baseline (ours)
- Training: 15 h on 4x RTX 2080 Ti = 116,845 updates, warm-started from JODO (2.5M steps).
- Sampling: 256 molecules at 1000 steps took **15.9 min on one GPU** (05:47:00 -> 06:02:52 on gnode068),
  i.e. ~3.7 s/molecule, ~0.00375 s per molecule-step at batch 16.
- Results: MAE alpha 1.576 bohr^3, mu 0.683 D; validity 96.5% (3D); FCD-3D 2.29.
- Paper Twigs (10k samples): alpha 1.46, mu 0.712. Paper JODO: alpha 1.52, mu 0.717.

### Projected ADA sampling cost (1000 steps unless noted)
| Job | 1 GPU | 4 GPUs (sharded) |
|---|---|---|
| 256 samples | 16 min (measured) | ~4 min |
| 2,048 samples | 2.1 h | ~32 min |
| 10,000 samples (paper protocol) | 10.4 h | **~2.6 h** |
| 10,000 samples @ 100 steps | 1.0 h | ~16 min |

## What the literature offers

### A. Efficiency / time (inference)
1. **Predictive feature caching** (Sommer et al., TMLR 2026, arXiv 2510.04646). Training-free. Predicts
   intermediate hidden states across solver steps (TaylorSeer-style Taylor extrapolation, or Adams-Bashforth
   "AB-Cache") directly on the SE(3)-equivariant backbone. Reported: "a twofold reduction in wall-clock
   inference time at matched sample quality and a speedup of up to 3x with minimal sample quality
   degradation", up to 7x combined with other lossless optimizations. Code: PrunaAI/caching-for-molecule-generation.
   **Fit for Twigs: excellent.** Needs no retraining; works on a pretrained model. Our checkpoint is done.
2. **Distribution matching distillation** (FlashMol, arXiv 2605.07020). 4-step generation from a 1000-step
   GeoLDM teacher, "up to 250x acceleration", via DMD + timestep respacing + a JS-divergence diversity term.
   Notably they report the *respacing alone* reaches teacher quality at 16 NFEs. Training cost: 8 A100s,
   5-10 epochs per student. **Fit: the respacing trick is cheap and worth trying; full DMD is expensive.**

### B. Quality (property alignment)
3. **MolGuidance** (arXiv 2512.12198). Integrates classifier-free guidance, **autoguidance**, and model
   guidance in an SE(3) flow-matching molecule model; hybrid strategy guiding continuous (velocity) and
   discrete (logits) modalities separately with guidance scales tuned by Bayesian optimization. Claims SOTA
   property alignment on QM9/QMe14S. **Fit: directly portable; Twigs currently has no guidance-weight knob
   at all in the released sampler.**
4. **PropMolFlow** (arXiv 2505.21469). Property-guided flow matching; studies property-embedding choices and
   finds the choice matters hugely (gap MAE varies >40%, 391 -> 551 meV, across embedding variants). Also
   shows generated-geometry relaxation materially changes measured MAE. **Fit: embedding ablation is cheap
   and may explain part of the Twigs gain; the relaxation caveat affects how we report MAE.**

### C. LLM / chain-of-thought (the user's idea)
5. **Diffusion-of-Thought** (arXiv 2402.07754, HKUNLP). Reasoning steps "diffuse over time" in a diffusion
   *language* model; trades compute for accuracy, shows self-correction. The reverse direction of the idea:
   diffusion used to do CoT, not CoT used to do diffusion.
6. **DiffCoT** (arXiv 2601.03559). Recasts CoT as iterative denoising at the reasoning-step level with a
   sliding window and a causal noise schedule, while keeping token-level autoregression. Closest published
   analogue to "make a model's CoT emulate the diffusion process".
7. **M4olGen** (arXiv 2601.10131, Mila). Multi-agent, multi-stage molecule generation under *precise numeric
   multi-property constraints*; fragment-level edits + GRPO refinement that "explicitly minimize the property
   errors toward our target". This is the real competitor to Twigs' use case, done with LLMs.
8. **MolRGen** (arXiv 2603.18256). Benchmark + verifier for reasoning LLMs on de novo generation; GRPO
   fine-tuning of a 128B model improves scores "at the cost of a diversity-exploitation trade-off".

## Ranked candidate directions

| # | Direction | Novelty | ADA cost | Risk |
|---|---|---|---|---|
| 1 | Sampling-step sweep + loop-guidance ablation on our checkpoint | low (diagnostic) | ~1-2 h | very low |
| 2 | Predictive feature caching for the Twigs trunk+stem sampler | medium-high (first for multi-flow) | ~4-6 h | low |
| 3 | Guidance-weight / autoguidance for trunk and stems separately | high | ~6-10 h | medium |
| 4 | Stem-schedule decoupling (properties denoise on their own schedule) | high | ~20-30 h (needs training) | medium |
| 5 | LLM CoT emulating loop guidance | high but crowded | ~30+ h | high |

Direction 1 is a prerequisite for 2 and 3: we do not yet know the step-count/quality curve for Twigs.
