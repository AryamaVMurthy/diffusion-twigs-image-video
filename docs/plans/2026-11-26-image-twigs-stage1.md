# Image Twigs Stage 1: End-to-End Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or subagent-driven-development) to implement this plan task-by-task. Every task has a gate; do not start the next phase until the gate passes.

> **Status (2026-11-26): executed end to end. Results: [../RESULTS.md](../RESULTS.md).**

**Goal:** Train and evaluate "Image Twigs" on Modal. A frozen Sana-0.6B-512px trunk with LoRA generates RGB from any nonempty subset of {text, segmentation, depth, boxes}. Three internal "twig" states (seg/depth/box) co-evolve with RGB during sampling. The study measures whether feeding those evolving states back into the trunk (variant C) improves condition adherence over auxiliary heads alone (variant B) and plain conditioning (variant A).

**Architecture:** All original weights stay frozen: Sana transformer, DC-AE and Gemma-2. Rank-8 LoRA goes on the attention projections, plus small CNN encoders. Their summed 64-channel features are projected to 1152 dims and added through zero-initialised residuals before transformer blocks 0, 9 and 18. Three 1×1-conv twig heads read the final hidden grid. One joint flow-matching loss trains everything in a single forward pass per example. Sampling is a shared Euler loop that updates RGB and all twig states together.

**Tech stack:** Python 3.11, PyTorch 2.5+, diffusers (pinned, needs `controlnet_block_samples` in `SanaTransformer2DModel.forward`), transformers (Gemma2, Depth Anything V2, Depth Pro, Mask2Former, DETR, CLIP), peft, torchmetrics, scipy, pycocotools, Modal (all compute), pytest.

**Source spec:** `Image_Twigs_Stage1_Plan_Updated (1).pdf` (sections referenced below as PDF §n). The PDF is a starting point, not a contract. This revision (v2) deliberately changes data scale, batch/steps, condition resolution, guidance and the sampler. Every change is listed in §0 with its reason.

**Compute envelope (hard target):** **core plan ≤ $30** including contingency (≈ 12 GPU-h, mostly cheap A10G hours). This fits inside Modal's free $30/month Starter credits. **Workspace hard cap: $50.** The $20 between them is reserved for one late-bug retrain/re-eval or the twig-count ablation, never both. Main A/B/C training ≤ 0.45 H100-hour per variant. Details in §1.3.

---

## 0. Decisions that pin down or deviate from the PDF

These were checked against the actual checkpoint and library source on 2026-11-26.

| # | Topic | Decision | Why |
|---|---|---|---|
| D1 | Checkpoint | `Efficient-Large-Model/Sana_600M_512px_diffusers` (Apache-2.0, **not gated**; Gemma-2-2B text encoder ships inside the repo) | Verified config: 28 blocks, 36 heads × 32 = **1152** hidden, `in/out_channels=32`, `patch_size=1`, `sample_size=16` → 256 tokens. Cross-attn 16 heads × 72. `caption_channels=2304`. |
| D2 | VAE | Bundled `AutoencoderDC` (f32c32), **scaling_factor = 0.41407**. Latent = `vae.encode(x).latent * 0.41407`, decode with `/ 0.41407`. | From `vae/config.json`. |
| D3 | Time convention | t ∈ [0,1], 0 = clean. `z_t = (1−t)z₀ + tε`, `v* = ε − z₀`. Transformer receives `timestep = 1000·t`. | Matches the diffusers Sana LoRA trainer (`noisy = (1−σ)x + σ·noise`, `target = noise − x`, timesteps = σ·1000). |
| D4 | Train-time t sampling | **Shifted logit-normal:** `u = sigmoid(N(0,1))`, `t = 3u / (1 + 2u)`. Weighting = none. Kept as a config switch. | Inference uses `flow_shift = 3.0` (from `scheduler_config.json`). **Gotcha:** the diffusers Sana LoRA trainer builds `FlowMatchEulerDiscreteScheduler` from a DPM-Solver config. That scheduler ignores the unknown `flow_shift` key, so it silently trains with shift 1.0 and uniform t. We train on the same shifted distribution we sample with, and record the deviation. |
| D5 | Injection mechanism | Block 0: forward hook on `transformer.patch_embed` adds `r0`. Blocks 9 and 18: diffusers' native `controlnet_block_samples` argument. `samples[7] = r9` is added after block 8, `samples[16] = r18` after block 17, and every other entry is the integer `0`. No monkey-patching of `forward`. | Verified in source: `if 0 < index_block <= len(samples): hidden += samples[index_block-1]` runs after block `index_block`. It works with and without gradient checkpointing. |
| D6 | Twig-head input | The **input to `proj_out`**, captured with a forward pre-hook: the final hidden grid after Sana's timestep-modulated `norm_out`. | This is exactly the representation the native RGB head sees, and it already carries t. |
| D7 | Prompt encoding | Positive prompts: `pipe.encode_prompt(..., complex_human_instruction=<pipeline default CHI>, max_sequence_length=300)`. Null prompt: the pipeline's **negative-prompt path** (`""`, *no* CHI, 300 tokens). | Verified: `encode_prompt`'s own default is `complex_human_instruction=None`, but `__call__` passes the CHI list, and negative prompts use `complex_human_instruction=False`. Get the CHI list with `inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default` rather than copying text. |
| D8 | Text cache | Cache **2 captions** per train image (all 5 for val). **Compact** each to its valid tokens and store **packed** (one flat `[ΣL_i, 2304]` fp16 tensor plus offsets). Re-pad to `L_max` per batch with mask 0. | Cross-attention has no positional encoding on keys, and `caption_projection`/`caption_norm` work per token. Dropping masked rows is therefore mathematically lossless (a GPU test proves it). With about 25 valid tokens per caption, 30k captions take about 3.5 GB instead of about 40 GB padded. Two captions halve Gemma preprocessing time compared with 5 while keeping caption augmentation. |
| D9 | Data loading | The whole training cache (about 6 GB for 15k images) is loaded once into **pinned host RAM**. Each step gathers its batch by index and copies it with `non_blocking=True`. No `DataLoader`. | One batch is about 15 MB, so the copy is negligible. Keeping the cache off the GPU is what makes the cheap 24 GB **A10G** usable for all development work (D14). The data path is identical on every GPU type. |
| D10 | Encoders | Separate fixed and evolving encoders per modality (6 small CNNs). No extra role embedding. **Fixed** encoders take **64×64** inputs and downsample with two stride-2 3×3 convs. **Evolving** encoders stay 16×16 (3×3 → SiLU → 1×1, as in the PDF). | Separate weights already encode role. Fixed conditions at 64×64 keep 4× more spatial detail for almost no compute, and adherence is scored at 512 px. The twig states must stay in token space (16×16) because the heads denoise them there. |
| D11 | Seg target | Class fractions normalised over **valid (non-void) pixels** per cell. Loss weight per cell = valid fraction. | Keeps target rows on the simplex. Void cells contribute nothing. |
| D12 | Box conditions | Box *conditions* are rasterised **on the fly on the GPU** from per-image box lists, which allows box removal. Box *targets* are the precomputed full-box occupancy. | Box removal changes the condition, not the clean twig target. |
| D13 | Matched RNG | Separate `torch.Generator`s per purpose: data order, t, RGB noise, each twig's noise, masking and caption choice. | A, B and C see identical batches, t, RGB noise and masks even though A draws no twig noise. |
| D14 | GPU | **Split by job type** (§1.3). **A10G** (24 GB, $1.10/h) for development: setup, GPU tests, preprocessing, overfit/smoke/debugging, and debug/pilot eval. **H100** for the reported runs: main A/B/C training, main eval, and *all* reported latency/VRAM numbers. A measured cost-per-step rule in Task 4.6 can swap the H100 for an L40S. | Development jobs spend most of their time loading weights, reading volumes and waiting on a human, so the cheapest adequate hour wins. A10G is enough once the cache lives in host RAM (D9). Reported runs are pure throughput: the H100 has about 5× the A10G's dense bf16 compute and 5× its memory bandwidth for 3.6× the price, so it is the cheapest per step. All variants are trained and timed on the same GPU type, so comparisons stay matched. |
| D15 | Guidance | **Joint-condition CFG.** Train with an **empty condition set** in 10% of examples (null text and every spatial modality absent). At sampling: `v = v_∅ + s·(v_c − v_∅)` for RGB **and** all twig velocities, where `v_∅` drops all conditions. Choose s ∈ {2, 3, 4.5} on the **pilot split using variant A only**, then freeze it for all variants. Keep a CFG = 1 track on the pilot. | The PDF's CFG = 1 gives clearly degraded Sana images. Mask2Former, DETR and Depth Pro are trained on real photos, so blurry images would push every adherence metric toward the floor and hide the B-vs-C signal. Text-only CFG would do nothing for the subsets without text, so the guidance covers all conditions. Tuning on A only avoids choosing a scale that favours C. Costs 2 NFE per step at inference and nothing at training. |
| D16 | Training budget | **Batch 32, 4,000 steps** (128k example presentations, about 8.5 epochs of 15k images), matched across A/B/C. Warmup 200 steps. Checkpoints at 1k/2k/4k. A 6k extension happens only under the Phase 6 rule **and** if the budget gate allows it (+≈ $2.5). | The PDF's 16k presentations over 5k images is very small for learning spatial control. At an estimated 0.15 to 0.3 s/step on an H100 this is about 15 to 25 minutes (≈ $1.7) per variant. |
| D17 | Data scale | **15,000** COCO train2017 images (PDF: 5,000). Val: 700 (debug 10, pilot 50, **test 200**, reserve 440), plus 1,000 extra val images (RGB only) as the KID reference. | 3× the PDF's data cuts overfitting at 8.5 epochs. Training cost depends on steps, not dataset size, while preprocessing scales linearly. 15k keeps GPU preprocessing at about 1.5 A10G-hours (≈ $2). |
| D18 | Sampler | **DPM-Solver++(2M), flow sigmas, shift 3, 20 steps** (Sana's native solver), with one diffusers scheduler instance per state. Euler with 20 steps is a pilot robustness check, and Euler with 50 steps is a near-converged reference on the debug split. | It is second-order at 1 NFE per step, the same cost as Euler. RK/Heun would need 2 NFE per step. RGB plus twigs is one joint ODE, so any solver over the stacked state is valid (§6). |
| D19 | Test size | Main test uses **200** untouched val images (PDF: 100) × 15 subsets × A/B/C, with 1 seed. | Bootstrap CIs over image IDs tighten by about √2. Generation and scoring add about 2 GPU-hours. |
| D20 | Twig-head parameterisation (**added after the overfit test**) | Twig heads predict the **clean twig x̂₀**. The velocity is derived as `v̂ = (z_t − x̂₀) / max(t, 0.05)`. The loss is still velocity MSE (x-prediction with v-loss, as in Li & He 2025). Config `twig_param: x0`. | The PDF's direct-v heads see their noisy state only through a 64-channel encoding, which cannot carry 133 (seg) or 80 (box) independent noise channels. The overfit run plateaued at L ≈ 1.0 = Var(ε). With x0 heads, overfit seg loss fell 3.96 → 0.08 and box 3.82 → 0.06. Same for B and C. |

---

## 1. Compute plan on Modal

### 1.1 Account bootstrap (user does this once, locally)

```bash
pip install "modal>=1.0"
modal token set --token-id <ID> --token-secret <SECRET>   # writes ~/.modal.toml
modal profile current                                      # verify
```

Run `modal token set` in your own terminal rather than pasting the secret into chat. Also **set a workspace spending limit of $50** in the Modal dashboard (Settings → Usage/Billing). The core plan targets ≤ $30 (§1.3). All models are ungated, so no HF token is needed. Optionally `modal secret create huggingface HF_TOKEN=...` to avoid anonymous rate limits.

### 1.2 Persistent volumes

| Volume | Mount | Contents |
|---|---|---|
| `twigs-hf-cache` | `/hf` | `HF_HOME` (Sana ≈ 12 GB fp32+fp16 files, evaluators) |
| `twigs-data` | `/data` | COCO raw subset, splits, preprocessed caches |
| `twigs-runs` | `/runs` | configs, metrics, checkpoints, generations, scores, reports |

Rules: call `vol.commit()` after every write that another container must see (checkpoints, cache shards). Call `vol.reload()` at the start of any function that reads something another container wrote.

### 1.3 GPU choice and cost

**Rates used** (Modal per-second billing, converted to hours; recheck modal.com/pricing before launch):

| Resource | Rate |
|---|---|
| A10G 24 GB | $1.10 / h |
| H100 80 GB | $3.95 / h |
| CPU | $0.047 per physical core-hour |
| Memory | $0.008 per GiB-hour |
| Starter plan | $0 fee, **$30/month free credits** |

GPU containers are also billed for their CPU and RAM. Every GPU function therefore requests a lean `cpu=4, memory=24576`, which adds about $0.38/h per container. That is enough for the 6 GB pinned cache plus model loading. Download functions use `cpu=2`, since they are I/O-bound.

**Throughput estimate.** A training step at batch 32 processes 8,192 tokens at about 1.2 GFLOP/token forward, roughly 25 to 30 TFLOP per step including backward. Backward computes activation gradients only, not base-weight gradients.

| | Dense bf16 | Memory bandwidth | Est. s/step | 4k steps + ~8 min load/val/ckpt | Est. cost per variant |
|---|---|---|---|---|---|
| A10G | ~125 TFLOPS (realistic ≪) | 0.6 TB/s | 0.8 to 1.6 | 1 to 2 h | $1.5 to $3.0 |
| H100 | ~989 TFLOPS | 3.35 TB/s | 0.15 to 0.3 | 0.25 to 0.45 h | **$1.2 to $1.9** |

The PDF's 2 to 8 s/step at batch 8 is very conservative. Ruled out: the L4 is too slow for the evaluators, the L40S saves nothing over the A10G for dev or over the H100 for throughput, and the A100 costs more per FLOP than the H100.

**Measured decision rule (Task 4.6).** The dev smoke test already measures A10G s/step. Run the same 100 steps once on an H100 (≈ $0.7). Compute `cost/step = price × s/step`. The reported runs use whichever is cheaper per step: expected H100, and it is also 4 to 6× faster wall clock. Record the numbers in `docs/compute_log.md`. Whichever GPU wins, **all** variants train and are timed on that one type. Timing runs use `gpu="H100!"` so Modal cannot silently upgrade the card to an H200, and `env_check` prints the GPU name to confirm.

**Budget by stage (core plan).**

| Stage | Modal function | GPU | Fan-out cap | Est. wall | GPU-h | Total $ (GPU + CPU/RAM) |
|---|---|---|---|---|---|---|
| Env check, Sana sanity, GPU tests | `env_check`, `sanity_generate`, `gpu_tests` | A10G | 1 | 30 min | 0.5 | 0.7 |
| COCO download + spatial maps | `download_coco`, `preprocess_spatial.map` | none (CPU) | 4 | 1 h | 0 | 0.5 |
| Latents + depth + Gemma (15k train + 700 val; 33.5k captions) | `preprocess_gpu.map` | A10G | 2 | 45 min | 1.5 | 2.2 |
| Overfit + smoke + debugging reruns | `train` | A10G | 1 | over 1 to 2 days | 3.0 | 4.4 |
| H100 smoke (decision rule) | `train` | H100 | 1 | 10 min | 0.15 | 0.7 |
| Debug + pilot eval (~3,200 images) | `generate.map`, `score.map` | A10G | 2 | 30 min | 1.0 | 1.5 |
| **Main training A, B, C** (4k × batch 32, parallel) | `train.map` | H100 | 3 | ~25 min | 1.2 | 5.2 |
| **Main eval** (~13.4k images: main, baseline, D, partial, trajectories; scoped scoring; timing) | `generate.map`, `score.map`, `timing` | H100 | 4 | ~25 min | 1.3 | 5.6 |
| **Subtotal** | | | | | **≈ 8.7** (6 A10G + 2.7 H100) | **≈ $21** |
| Contingency (≈ 35%: about 3 A10G-h of extra debugging + 0.6 H100-h of reruns) | | mixed | | | 3.6 | 7 |
| **Core total** | | | | | **≈ 12 GPU-h** | **≈ $28** |

Two choices keep this cheap. **A10G for all dev work** (D9 makes it fit) halves the per-hour cost of the most uncertain bucket, debugging. **Scoped scoring** (§7.4) runs each evaluator only where its metric is reported, which roughly halves the Depth Pro and Mask2Former time.

**Reserve between $30 and the $50 cap** (pick at most one large item, after the main results exist):

| Option | Est. cost |
|---|---|
| 6k-step extension of A/B/C (Phase 6 rule) | ≈ $2.6 |
| Chained 4M-style static baseline (200 × 15, C → A) | ≈ $1.5 |
| Late-bug insurance: full retrain + re-eval of A/B/C | ≈ $11 |
| Single-twig ablation: C_seg, C_depth, C_box trained + main eval | ≈ $10 |
| 2 extra seeds on main | ≈ $7 |

**Credits and spend control.**
- The core plan (≈ $28) fits inside the Starter plan's $30/month free credits. If the work runs into December, that month's $30 also applies, and that is the natural place for the reserve items.
- Set the **workspace spending limit to $50**. It is a hard ceiling, so a runaway job cannot exceed it.
- **Cumulative spend gates** (dashboard Usage page, logged in `docs/compute_log.md`):

| After phase | Spend ≤ |
|---|---|
| 2 (data) | $4 |
| 4 (dev/debug) | $10 |
| 7.3 (pilot) | $12 |
| 6 (main training) | $18 |
| 7.5 (main eval) | $25 |

  If any gate is exceeded by more than $3, **stop and ask** before continuing.
- **Per-function caps.** `max_containers`: preprocess 2, train 3, generate 4, score 4. `timeout`: train 1.5 h (H100) / 3 h (A10G), preprocess shard 1 h, generate/score shard 1 h, every dev run ≤ 30 min. No function has `min_containers` or keep-warm, so nothing bills while idle.
- **Free debugging first.** Every piece of logic must pass the local CPU tests on the tiny Sana (§2) before it touches a GPU. A failed GPU run should only ever reveal real-weights or numerical issues, never plumbing bugs.
- Volume storage (≈ 45 GB: HF cache 20, COCO subset 4, caches 8, runs ≤ 12) is not a meaningful cost driver. Delete `twigs-data/coco/raw` after preprocessing if storage ever shows up on the bill.

### 1.4 Operational rules

- Launch every long job with `modal run --detach ...` so a laptop disconnect does not kill it.
- Every GPU function: `timeout` ≥ 2× expected runtime, `retries=modal.Retries(max_retries=1)`. Training writes resumable checkpoints (trainable params + optimizer + all generator states + step).
- Fan out with `.map()` over shards. Cap fan-out with `max_containers` (≤ 4, train 3) so one bug cannot burn money in parallel.
- Pull results down with `modal volume get twigs-runs eval/main/report ./results/main`.

---

## 2. Repository layout

```
Multi-modal-reproduction/
├── docs/plans/2026-11-26-image-twigs-stage1.md   (this file)
├── pyproject.toml                 # pinned deps; pytest config
├── modal_app.py                   # Modal app, image, volumes, all remote functions + entrypoints
├── configs/
│   ├── base.yaml                  # shared training recipe
│   ├── A.yaml  B.yaml  C.yaml     # variant overrides
│   ├── C_seg.yaml ... C_seg_depth.yaml   # optional twig-count ablations
│   ├── eval_debug.yaml  eval_pilot.yaml  eval_main.yaml
├── twigs/
│   ├── constants.py               # channel counts, modality names, inject blocks, scaling factor, shift
│   ├── rng.py                     # named generator bundle, deterministic per-item seeds
│   ├── config.py                  # dataclass + YAML loading/merging
│   ├── data/
│   │   ├── coco.py                # annotation loading, category maps, split selection
│   │   ├── geometry.py            # resize/crop params, box transform/clip/filter
│   │   ├── rasterize.py           # seg area-pooling, box occupancy (numpy + torch GPU version)
│   │   ├── depth.py               # DA-V2 inference + robust normalisation
│   │   ├── encode.py              # DC-AE latents, Gemma prompt/null embeddings + compaction
│   │   ├── store.py               # safetensors shard writer/reader, GPU-resident TrainStore
│   │   └── masking.py             # 4M-style subset + partial masking → condition tensors
│   ├── model/
│   │   ├── sana.py                # load pipeline pieces, freeze, add LoRA, cast LoRA to fp32
│   │   ├── modules.py             # SmallEnc, TwigHead
│   │   └── twig_model.py          # TwigModel wrapper (hooks + controlnet_block_samples)
│   ├── train/
│   │   ├── loss.py                # corruption, targets, per-modality masked MSE
│   │   └── loop.py                # optimizer groups, warmup, clip, logging, ckpt/resume
│   ├── sample/
│   │   ├── solvers.py             # time grid, Euler, per-state DPM-Solver++(2M)
│   │   ├── sample.py              # joint sampling loop, snapshots, joint CFG, feedback interventions
│   │   └── manifest.py            # frozen generation manifests (ids × subsets × seeds × masks)
│   └── eval/
│       ├── evaluators.py          # CLIP, Mask2Former, DETR, Depth Pro wrappers + label maps
│       ├── metrics.py             # mIoU (pooled), box matching/recall/AP50, depth alignment, CLIPScore
│       ├── bootstrap.py           # paired bootstrap CIs over image IDs
│       ├── timing.py              # latency / VRAM / NFE
│       └── report.py              # CSV aggregation, tables, plots, contact sheets, preference HTML
└── tests/
    ├── test_geometry.py  test_rasterize.py  test_masking.py  test_flow.py
    ├── test_modules.py   test_twig_model_tiny.py  test_solvers.py
    ├── test_metrics.py   test_bootstrap.py  test_manifest.py
    └── gpu/   (run on Modal via `modal run modal_app.py::gpu_tests`)
        ├── test_sana_zero_init_equivalence.py
        ├── test_text_compaction.py
        ├── test_sampler_matches_pipeline.py
        ├── test_vae_roundtrip.py
        └── test_evaluator_ceilings.py
```

**Local vs remote testing:** CPU tests use a **tiny randomly initialised `SanaTransformer2DModel`** (20 layers, hidden 16), so model-wrapper logic is tested on the laptop in seconds. Anything that needs real weights runs under `tests/gpu/` on Modal.

---

## 3. Data contracts (what the cache must contain)

Twig states and targets are 16 × 16, aligned with Sana's 256 latent tokens in row-major order. Fixed conditions are 64 × 64 (D10) and are aligned so that each 4 × 4 block of the 64-grid is exactly one 16-grid cell. N = 15,000 (train).

| Key | Shape / dtype | Range | Notes |
|---|---|---|---|
| `latent` | `[N,32,16,16]` fp32 | ~N(0,1) | DC-AE encode of the 512 crop × 0.41407 |
| `seg_frac` | `[N,133,16,16]` fp16 | [0,1], columns sum to 1 where valid | **twig target**: panoptic category fractions over valid pixels |
| `seg_valid` | `[N,1,16,16]` fp16 | [0,1] | fraction of non-void pixels per cell (loss weight) |
| `seg_cls128` | `[N,128,128]` uint8 | 0..132, 255 = void | mode-downsampled class map. At train time: one-hot → avg-pool to 64×64 fractions + 64×64 valid fraction (**fixed condition**) |
| `depth` | `[N,1,16,16]` fp16 | [0,1] | **twig target**: robust-normalised DA-V2 inverse depth, area-pooled |
| `depth64` | `[N,1,64,64]` fp16 | [0,1] | **fixed condition** |
| `box_occ` | `[N,80,16,16]` fp16 | [0,1] | **twig target**: per-class union occupancy (all boxes) |
| `boxes` | `[N,Bmax,5]` fp32 + `n_boxes [N]` | pixels in 512 crop | `(x1,y1,x2,y2,cls80)`, crowd excluded, padded. Rasterised on the GPU to 64×64 for the **fixed condition** (D12) |
| `text_packed` | `[ΣL_i,2304]` fp16 + `text_offsets [N·2+1]` int64 | | compacted Gemma states, 2 captions per train image (D8) |
| `null_emb` | `[L0,2304]` | | negative-prompt path, compacted (`L0` is usually 1) |
| `image_id` | `[N]` int64 | | COCO id |

**Val only (eval references, 512 px):** `ref512/<id>.npz` holds `seg_cls512` (uint8, 255 = void), `depth512` (fp16), `rgb512` (png), plus `boxes`.

**Twig clean states** are built at load time: `x_seg = 2·seg_frac − 1`, `x_depth = 2·depth − 1`, `x_box = 2·box_occ − 1`.

---

## 4. Model specification (core code)

```python
# twigs/constants.py
TWIGS = ("seg", "depth", "box")
COND_MODS = ("text", "seg", "depth", "box")
CH = {"seg": 133, "depth": 1, "box": 80}
INJECT_BLOCKS = (0, 9, 18)
VAE_SCALE = 0.41407
FLOW_SHIFT = 3.0
ENC_CH = 64
```

```python
# twigs/model/modules.py
import torch, torch.nn as nn

class SmallEnc(nn.Module):
    """Evolving-state encoder (16x16 -> 16x16). PDF §1: 3x3 conv -> SiLU -> 1x1 conv, 64 channels."""
    def __init__(self, cin: int, cout: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.SiLU(), nn.Conv2d(cout, cout, 1))
    def forward(self, x): return self.net(x)

class FixedEnc(nn.Module):
    """Fixed-condition encoder (64x64 -> 16x16), D10: two stride-2 3x3 convs then 1x1."""
    def __init__(self, cin: int, cout: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(cout, cout, 1))
    def forward(self, x): return self.net(x)

class TwigHead(nn.Module):
    """PDF §1: concat(final hidden grid, own encoded noisy state) -> 1x1 -> SiLU -> 1x1."""
    def __init__(self, cout: int, hidden: int = 1152, enc: int = 64, mid: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(hidden + enc, mid, 1), nn.SiLU(), nn.Conv2d(mid, cout, 1))
    def forward(self, h, e): return self.net(torch.cat([h, e], dim=1))
```

```python
# twigs/model/twig_model.py
import torch, torch.nn as nn
from twigs.constants import TWIGS, CH, INJECT_BLOCKS, ENC_CH
from twigs.model.modules import SmallEnc, FixedEnc, TwigHead

class TwigModel(nn.Module):
    """variant: 'A' (fixed adapters only) | 'B' (+ twig heads) | 'C' (+ evolving-state injection)."""
    def __init__(self, transformer, variant: str, twigs=TWIGS, inject_blocks=INJECT_BLOCKS):
        super().__init__()
        assert variant in ("A", "B", "C") and inject_blocks[0] == 0
        self.tr, self.variant = transformer, variant
        self.twigs = tuple(twigs) if variant in ("B", "C") else ()
        cfg = transformer.config
        d = cfg.num_attention_heads * cfg.attention_head_dim
        self.d, self.inject_blocks = d, inject_blocks
        self.fixed_enc = nn.ModuleDict({m: FixedEnc(CH[m] + 1, ENC_CH) for m in TWIGS})   # 64x64 in; +1 = visibility mask
        self.evol_enc = nn.ModuleDict({m: SmallEnc(CH[m], ENC_CH) for m in self.twigs})
        self.heads = nn.ModuleDict({m: TwigHead(CH[m], d, ENC_CH) for m in self.twigs})
        self.to_hidden = nn.Sequential(nn.Conv2d(ENC_CH, d, 1), nn.SiLU())
        self.inject = nn.ModuleList(nn.Linear(d, d) for _ in inject_blocks)
        for lin in self.inject:                       # zero-init residuals => exact Sana at step 0
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        self._res0, self._h = None, None
        transformer.patch_embed.register_forward_hook(self._add_res0)
        transformer.proj_out.register_forward_pre_hook(self._grab_h)

    def _add_res0(self, mod, args, out):
        return out if self._res0 is None else out + self._res0.to(out.dtype)

    def _grab_h(self, mod, args):
        self._h = args[0]

    def forward(self, z_rgb, z_twig, t, text_emb, text_mask, cond, z_inject=None, inject_evolving=True):
        """
        z_rgb [B,32,16,16]; z_twig {m: [B,C_m,16,16]} noisy twig states (centred range)
        t [B] in [0,1]; text_emb [B,L,2304]; text_mask [B,L]
        cond {m: (value [B,C,64,64] in [0,1], vis [B,1,64,64], present [B])} for m in seg/depth/box
             (an all-absent cond = the CFG-unconditional branch, D15)
        z_inject: optional {m: tensor} used ONLY for trunk injection (feedback interventions); defaults to z_twig
        """
        B, n_blocks = z_rgb.shape[0], len(self.tr.transformer_blocks)
        feat = 0
        for m in TWIGS:
            v, vis, present = cond[m]
            f = self.fixed_enc[m](torch.cat([v * vis, vis], dim=1))
            feat = feat + f * present.view(B, 1, 1, 1).to(f.dtype)   # absent modality => exactly zero
        evo_head = {m: self.evol_enc[m](z_twig[m]) for m in self.twigs}
        if self.variant == "C" and inject_evolving:
            evo_inj = evo_head if z_inject is None else {m: self.evol_enc[m](z_inject[m]) for m in self.twigs}
            for m in self.twigs:
                feat = feat + evo_inj[m]
        tok = self.to_hidden(feat).flatten(2).transpose(1, 2)        # [B,256,d], row-major like patch_embed
        res = [lin(tok) for lin in self.inject]
        samples = [0] * (max(self.inject_blocks[1:]) if len(self.inject_blocks) > 1 else 0)
        for r, blk in zip(res[1:], self.inject_blocks[1:]):
            samples[blk - 2] = r                                       # added after block blk-1 == before block blk
        self._res0 = res[0]
        try:
            v_rgb = self.tr(hidden_states=z_rgb, encoder_hidden_states=text_emb,
                            encoder_attention_mask=text_mask, timestep=t * 1000.0,
                            controlnet_block_samples=samples or None, return_dict=False)[0]
        finally:
            self._res0 = None
        h = self._h.transpose(1, 2).reshape(B, self.d, 16, 16)
        v_twig = {m: self.heads[m](h, evo_head[m]) for m in self.twigs}
        return v_rgb, v_twig
```

Index check for D5: for block 9, `samples[7]` is added after block `index_block = 8`, so it enters block 9. For block 18, `samples[16]` is added after block 17. In general, the residual for block `b` sits at index `b − 2`. `test_injection_points` pins this down.

**LoRA and dtype (`twigs/model/sana.py`):**
1. Load the transformer in bf16 and call `requires_grad_(False)` on everything.
2. `transformer.add_adapter(LoraConfig(r=8, lora_alpha=8, init_lora_weights="gaussian", target_modules=["to_q","to_k","to_v","to_out.0"]))`. This hits both `attn1` (Sana linear attention) and `attn2` (cross-attention): about 4.1M params.
3. Cast the LoRA params to fp32 (`diffusers.training_utils.cast_training_params`). New modules stay fp32.
4. The forward pass runs under `torch.autocast("cuda", dtype=torch.bfloat16)`. Losses are computed in fp32.
5. Assert that `proj_out`, `patch_embed`, `caption_projection` and every non-LoRA param have `requires_grad == False`.

**Trainable parameter budget (log it):** LoRA ≈ 4.1M. Fixed encoders ≈ 0.3M. Evolving encoders ≈ 0.2M. `to_hidden` 75k. Injection linears 3 × 1.33M ≈ 4.0M. Heads ≈ 0.4M. Total ≈ **9M** (C), against Sana's 590M frozen.

---

## 5. Training specification (core code)

```python
# twigs/train/loss.py
import torch, torch.nn.functional as F
from twigs.constants import FLOW_SHIFT

def sample_t(B, gen, device, shift=FLOW_SHIFT, scheme="shifted_logit_normal"):
    if scheme == "uniform_shift1":            # what the diffusers trainer effectively does (D4)
        return torch.rand(B, generator=gen, device=device)
    u = torch.sigmoid(torch.randn(B, generator=gen, device=device))
    return shift * u / (1 + (shift - 1) * u)

def corrupt(x0, t, eps):
    tt = t.view(-1, *([1] * (x0.ndim - 1)))
    return (1 - tt) * x0 + tt * eps, eps - x0   # z_t, target velocity

def masked_mse(pred, target, weight=None):
    se = (pred.float() - target.float()).pow(2).mean(dim=1, keepdim=True)   # mean over channels
    if weight is None:
        return se.mean()
    return (se * weight).sum() / weight.sum().clamp_min(1.0)
```

**One training step:**
1. Gather the batch from the GPU store with `gens.order`.
2. Build clean states: `x_rgb = latent`, plus each twig via `2p − 1`.
3. Draw `t = sample_t(B, gens.t)`, `ε_rgb ~ gens.rgb`, and `ε_m ~ gens[m]` for **all three twigs, in every variant** (D13).
4. Build `cond, text = masking.build(batch, gens.mask, gens.caption)` (§5.1).
5. Run `v_rgb, v_twig = model(z_rgb, z_twigs, t, text_emb, text_mask, cond)`.
6. Compute the loss. `L_rgb = masked_mse(v_rgb, target_rgb)`. For each twig m, `L_m = masked_mse(v_twig[m], target_m, w_m)`, where `w_seg = seg_valid` and the others use ones. Total: `L = L_rgb + 0.25·(L_seg + L_depth + L_box)` (variant A: `L = L_rgb`).
7. Backward, then `clip_grad_norm_(trainable, 1.0)` and an AdamW step.

### 5.1 Masking (PDF §3), `twigs/data/masking.py`

- **Empty set (D15):** with p = 0.1 the example gets **no** conditions (null text, all spatial `present = 0`). This trains the CFG-unconditional branch. Twigs and RGB stay supervised.
- **Subset (remaining 90%):** `k ~ U{1..4}`, then `present = randperm(4)[:k]` over `(text, seg, depth, box)`. This is uniform over size, then uniform within size. It yields all 15 nonempty subsets.
- **Partial (p = 0.3 per nonempty example):** for each *present* spatial modality independently, draw `r ~ U(0.1, 0.7)`. Seg and depth keep a random `round((1−r)·256)` of the 256 **token cells** (vis = 1 there). The mask is drawn at 16×16 and nearest-upsampled ×4 to the 64×64 condition grid, so masking always aligns with tokens. For boxes, flip a fair coin: either the same cell masking, or **box removal** that drops `ceil(r·n)` boxes but keeps at least one. Rasterise the remaining boxes on the GPU (D12).
- **Text:** if present, use caption `j ~ U{0..4}` from `gens.caption`. Otherwise use the null embedding and mask, padded to L.
- **Fixed-input values (all 64×64):** seg uses the 64×64 fractions from `seg_cls128` with `vis = cellvis · valid64`. Depth uses `depth64` with `vis = cellvis`. Box uses the 64×64 rasterised occupancy of the kept boxes with `vis = cellvis`. Absent modality: `present = 0`, value 0, vis 0, and features are multiplied by 0 in the model.
- **Invariant (asserted):** apart from the deliberate 10% empty-set examples, at least one visible condition. Either text is present, or some present spatial modality has `vis.sum() > 0` (and ≥1 box when boxes are the only one).
- **Never** mask target tokens. All four states stay supervised.

### 5.2 Optimizer and schedule (PDF §5)

- AdamW `(β=0.9, 0.999, eps=1e-8)`, weight decay 0.01. Param groups: LoRA at LR 1e-4, new modules at LR 3e-4. Linear warmup over 200 steps, then constant.
- **Batch 32** in one microbatch (D16). The activation memory for 8,192 tokens through a 590M model is only a few GB. Grad-accumulation code exists but is set to 1. If the smoke test runs out of memory (unexpected), fall back to 2 × 16.
- **4,000 steps.** Seed 0 for every run. Checkpoints at steps 100 (smoke), 1000, 2000, 4000, saving only trainable state plus optimizer and generator states. Commit the volume after each save.

### 5.3 Logging (every 10 steps → `metrics.jsonl`; plots produced by `report.py`)

- `L_rgb`, `L_seg`, `L_depth`, `L_box`, the total, LR, step time and peak VRAM.
- Grad norm per group: LoRA, fixed_enc, evol_enc, to_hidden, inject, heads.
- **Every 50 steps, per-loss gradient scale:** the grad norm of each loss term on the *shared* trainables (LoRA + inject + to_hidden), from separate `autograd.grad` calls on the same graph. This is the PDF's "log each loss and gradient scale separately".
- **Injection wake-up:** `‖r_k‖ / ‖hidden before block k‖` for k ∈ {0, 9, 18}.
- `L_rgb` binned by t into 5 bins, which catches time-convention bugs early.
- Every 1,000 steps: a fixed 8-image val sample grid (all 4 conditions; text only) at 20 DPM-Solver steps, CFG 1 and 3.

### 5.4 Loss-weight rule (PDF §4)

Keep 1 : 0.25 : 0.25 : 0.25. Change it **only** in one of two cases. (a) Per-loss gradient scale of any twig on the shared params is above 2× that of RGB for 200 or more consecutive steps: halve that twig's weight. (b) A twig loss shows no decrease over the first 500 steps: investigate before touching weights (§10). Any change applies to B and C equally and is recorded in the run config.

---

## 6. Sampling specification (core code)

**Why any ODE solver is valid here.** Stack all states into `Z = (z_rgb, z_seg, z_depth, z_box)`. The trained model defines one joint velocity field `dZ/dt = V(Z, t, cond)`. Feedback just means the RGB component of `V` depends on the twig components. Sampling integrates this single ODE from t = 1 to t = 0, so any solver applied to the whole stacked state is correct. Each state needs its own solver *history*, but all states share one time grid.

| Solver | NFE/step | Order | Role here |
|---|---|---|---|
| Euler | 1 | 1 | robustness check (pilot), clean step-by-step semantics for the interventions |
| **DPM-Solver++(2M), flow sigmas** | **1** | **2 (multistep)** | **primary** (Sana's native default, about the same quality as 2 to 3× more Euler steps) |
| Heun / RK2 / RK4 | 2 / 2 / 4 | 2 / 2 / 4 | not used: at matched NFE it is no better than 2M, and its intra-step evaluations blur what "one feedback step" means |
| Euler, 50 steps | 1 | 1 | near-converged reference on the debug split, to measure 20-step discretisation error |

```python
# twigs/sample/solvers.py
import copy, torch
from diffusers import DPMSolverMultistepScheduler
from twigs.constants import FLOW_SHIFT

def time_grid(n_steps, shift=FLOW_SHIFT, device="cpu"):
    s = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
    return shift * s / (1 + (shift - 1) * s)     # t_0 = 1 ... t_N = 0 (same map as Sana's flow_shift)

class EulerSolver:
    def __init__(self, n_steps, device, keys=None, sched_config=None):
        self.ts = time_grid(n_steps, device=device)
    def step(self, i, key, v, z):
        return z + (self.ts[i + 1] - self.ts[i]) * v

class DPMSolver2M:
    """Sana's native solver. One scheduler instance per state, because each keeps its own model-output history."""
    def __init__(self, n_steps, device, keys, sched_config):
        base = DPMSolverMultistepScheduler.from_config(sched_config)  # from Sana repo: flow_shift=3, use_flow_sigmas,
        base.set_timesteps(n_steps, device=device)                    # dpmsolver++, order 2, final_sigmas_type=zero
        self.ts = base.sigmas.to(device)          # n+1 flow sigmas, ~1 → 0 (this IS our t)
        self.timesteps = base.timesteps
        self.s = {k: copy.deepcopy(base) for k in keys}
    def step(self, i, key, v, z):                 # scheduler converts flow velocity → x0 = z − t·v internally
        return self.s[key].step(v, self.timesteps[i], z, return_dict=False)[0]
```

```python
# twigs/sample/sample.py
@torch.no_grad()
def sample(model, cond, text, z_init, solver="dpm2m", n_steps=20, feedback="on",
           cfg_scale=1.0, null_cond=None, null_text=None, snapshot_steps=(), perm=None, sched_config=None):
    """z_init: {'rgb': ..., 'seg': ..., ...} independent Gaussians (from manifest seeds).
       text = (emb, mask); null_* = the all-conditions-dropped inputs for joint CFG (D15).
       feedback: 'on' | 'off' (zero evolving features) | 'frozen' (inject initial noise forever)
                 | 'shuffled' (inject another item's states, via perm) | 'oracle' (diagnostic only:
                 inject (1-t)x0_twig + t*eps; never used for RGB, never in headline results)."""
    keys = ["rgb", *model.twigs]
    dev, B = z_init["rgb"].device, z_init["rgb"].shape[0]
    S = (DPMSolver2M if solver == "dpm2m" else EulerSolver)(n_steps, dev, keys, sched_config)
    z = {k: z_init[k].clone() for k in keys}
    snaps = {}
    for i in range(n_steps):
        t = S.ts[i]
        tb = t.expand(B)
        z_tw = {m: z[m] for m in model.twigs}
        z_inj, inj_on = _intervene(z_tw, z_init, feedback, perm, t)
        v_rgb, v_tw = model(z["rgb"], z_tw, tb, *text, cond, z_inject=z_inj, inject_evolving=inj_on)
        if cfg_scale != 1.0:   # unconditional = no text AND no spatial conds; twig STATES still injected
            u_rgb, u_tw = model(z["rgb"], z_tw, tb, *null_text, null_cond, z_inject=z_inj, inject_evolving=inj_on)
            v_rgb = u_rgb + cfg_scale * (v_rgb - u_rgb)
            v_tw = {m: u_tw[m] + cfg_scale * (v_tw[m] - u_tw[m]) for m in v_tw}
        v = {"rgb": v_rgb, **v_tw}
        if i in snapshot_steps:   # clean estimates x0_hat = z_t - t * v_hat (solver-independent)
            snaps[i] = {k: z[k] - t * v[k] for k in keys}
        z = {k: S.step(i, k, v[k], z[k]) for k in keys}
    return z, snaps   # decode only z['rgb'] with vae.decode(z['rgb'] / VAE_SCALE)
```

- Twig states are part of the ODE state, not conditions. In the CFG unconditional branch they are still injected (in C), so the guidance direction measures the effect of the *external conditions* only.
- Conditions are encoded once per batch. They are tensors reused every step and never overwritten by predictions.
- For A, the twig states dict is empty. For B, twigs evolve but are not injected.
- **Snapshots** for the trajectory study: with 20 steps, use steps {5, 10, 15} (25/50/75% progress), plus the final state.
- **Twig readout:** `p = clamp((z + 1)/2, 0, 1)`. Show seg as an argmax colour map, depth as a heat map, and box occupancy max over classes.

---

## 7. Evaluation specification (PDF §7 and §8)

### 7.1 Splits (frozen in `splits/val500.json`, seed 0)

From 700 eligible val2017 images: `debug` 10, `pilot` 50, **`test` 200**, `reserve` 440 (expansion). A disjoint set of 1,000 further val2017 images (RGB crops only) is the **KID real reference**. The selection filters are the same as for training (§Phase 2). Only the 700 need full preprocessing.

### 7.2 Generation manifests (`twigs/sample/manifest.py`)

One row per output: `image_id, subset_code (1..15 bitmask over text/seg/depth/box), variant, caption_idx (=0), seed_rgb, seed_twig, mask_spec`.
- `seed_rgb = seed_twig = hash64(image_id)`. The **same** RGB and twig noise is used across variants **and** subsets, so all comparisons are paired.
- `mask_spec` is either `full` or `{cells:25|50|75, seed}` / `{remove_boxes:0.5, seed}`.
- Save the manifest CSV and its sha256 together with checkpoint sha256s in `freeze.json` **before** any test-split generation (PDF "freeze checkpoints, conditions and seeds").

### 7.3 Runs

All runs use DPM-Solver++(2M), 20 steps and the frozen CFG scale s* unless stated.

| Run | Images | Conditions | Variants / settings | Outputs |
|---|---|---|---|---|
| debug (A10G) | 10 | all 15 | A, B, C. Also an Euler-50 reference for C | 450 + 150 |
| pilot: CFG sweep (A10G) | 50 | 7 (4 singles, T+S, T+D, all four) | **A only**, s ∈ {1, 2, 3, 4.5} → pick s* (best mean rank of supplied-condition metrics, ties → lower s) | 1,400 |
| pilot: comparison (A10G) | 50 | same 7 | B, C at s* (A at s* is reused from the sweep) | 700 |
| pilot: solver check (A10G) | 25 | same 7 | A, B, C with Euler-20 at s* | 525 |
| **main** (H100) | **200** | all 15 | A, B, C at s* | **9,000** |
| baseline (H100) | 200 | text only | frozen Sana (native pipeline, CFG 4.5) and the same at s* | 400 |
| D: feedback (H100) | 200 | 5 (all four, S, D, B, T+S) | C × {off, frozen, shuffled}. Oracle diagnostic on 20 images | 3,000 (+100) |
| partial (H100) | 20 | all four + 3 singles, × {25,50,75% cells, remove-50%-boxes} | A, B, C | 960 |
| trajectories (H100) | 10 | all four + T+S | B, C (snapshots at steps 5/10/15) | 40 with snapshots |
| reserve: twig-count | 200 | all 15 | C_seg, C_depth, C_box | 9,000 |
| reserve: chained (4M-style static) | 200 | all 15 | C twigs → frozen as fixed conds into A (2× NFE) | 3,000 |

The core plan generates ≈ 3,200 images on the A10G and ≈ 13,400 on the H100. Estimated generation cost: ≈ 0.07 s per image on the H100 at 40 NFE (CFG), batch 32.

### 7.4 Evaluators (frozen, run on decoded 512 px RGB)

**Scoped scoring (cost control).** Each output runs only the evaluators whose metric is *reported* for it:
- CLIP (cheap) on every output.
- Mask2Former only if seg is in the supplied subset. Depth Pro only if depth is. DETR only if boxes are.
- "Unprovided-condition agreement" uses every evaluator but only on the 50-image subset of main.
- The evaluator ceilings run once, on the 200 real test images.

This roughly halves the expensive Depth Pro and Mask2Former calls.

| Metric | Evaluator | Exact computation |
|---|---|---|
| CLIPScore ↑ | `openai/clip-vit-large-patch14` via `torchmetrics.multimodal.CLIPScore` | `100·max(cos,0)` against the supplied caption (`caption_idx`). Subsets without text get a separate "unprovided agreement" score against the same caption. |
| Seg mIoU ↑ | `facebook/mask2former-swin-large-coco-panoptic`, `post_process_semantic_segmentation` at 512 | Map evaluator label names to our 133 order (asserted 1:1). Ignore void and **non-visible** pixels (cell vis upsampled ×32). Pool intersection and union per class over all images in the cell (variant × subset), then average over classes with union > 0. |
| Depth RMSE ↓ / Spearman ↑ | `apple/DepthPro-hf` | Predicted depth → inverse depth (clamped). On valid visible pixels, fit `a > 0, b` by least squares onto the supplied DA-V2 normalised map (if `a ≤ 0`, set a = 0 and b = mean). Report aligned RMSE and Spearman ρ on 16,384 seeded pixels. Primary at 512 against `depth512`. Secondary on the 16 × 16 grid, which is exactly what the model was given. |
| Box recall@0.5 ↑ / mIoU of matches ↑ | `facebook/detr-resnet-50`, threshold 0.5 | Map labels 91 → 80 by name. Per class, run Hungarian matching on −IoU (`scipy.optimize.linear_sum_assignment`). A match counts if IoU ≥ 0.5. Recall = matches / supplied (visible) boxes. Report mean IoU over matches. **AP50** (`torchmetrics MeanAveragePrecision(iou_thresholds=[0.5])`, unthresholded detections) only when all boxes were supplied. |
| Realism | KID (`torchmetrics KernelInceptionDistance`, subset 100) | Per variant over its 3,000 main outputs vs the 1,000 real val crops. Also per subset group (text-only, single spatial, all four), with a low-power flag. No FID. |
| Cost | `timing.py` | Batch 1 and 16. 3 warmups, 20 timed reps, `torch.cuda.synchronize()`. Report ms/step, ms/decode, end-to-end ms/img, NFE, peak VRAM (`max_memory_allocated`) and trainable params. Train GPU-hours come from logged step times. |

**Evaluator ceilings (mandatory calibration):** run every evaluator on the **real reference RGB** of the test images. That gives an upper bound (Mask2Former mIoU vs COCO GT, DETR recall vs GT boxes, Depth Pro vs DA-V2 ρ, CLIPScore of real image vs caption). Report it beside every table. It also catches label-mapping bugs, which show up as near-zero ceilings.

### 7.5 Statistics (`twigs/eval/bootstrap.py`)

- The unit of resampling is the **image ID**. Within one subset, each image contributes one value per variant.
- Paired bootstrap of `C − B` and `B − A`: 2,000 resamples of the 200 IDs with replacement, 95% percentile CI. Pooled metrics (mIoU) are recomputed from pooled intersection/union inside each resample.
- For modality-level summaries across subsets: average each image over its subsets first, then bootstrap. Repeated conditions are **never** treated as independent samples.
- Report every subset, including negatives. The success criterion (PDF §8) is C > B on supplied-condition metrics, with no material KID or latency regression.

### 7.6 Outputs (`/runs/eval/<name>/report/`)

`per_image.csv` (one row per output × metric), `summary_by_subset.csv` with CIs, `ceilings.csv`, `timing.csv`, `freeze.json`. Plots: metric vs subset bars with CIs for A/B/C; adherence vs step for trajectories. Contact sheets with fixed IDs: `[ref RGB | visible conds | A | B | C | Sana-text-only]` plus evaluator overlays. `preference.html`: blind randomised B-vs-C and A-vs-C pairs, with the key stored separately and a CSV download of choices. `failures.md`: a categorised inspection of missing objects, wrong layout, texture and conflicting conditions.

---

## 8. Phased task list

Each task is: write the tests → see them fail → implement → see them pass → commit. Commands assume the repo root. `pytest` means local CPU tests, and `modal run modal_app.py::gpu_tests --k <expr>` means remote GPU tests.

### Phase 0: Repo and Modal bootstrap

**Task 0.1: Repo skeleton**
- `git init`, create `.gitignore` (**.env**, results/, *.pt, *.safetensors, .venv, __pycache__), `pyproject.toml` with pinned deps and `[tool.pytest.ini_options] testpaths=["tests"]`, and `norecursedirs=["tests/gpu"]` for local runs.
- Local env: `uv venv && uv pip install -e ".[dev]"` (CPU torch is fine).
- Commit: `chore: scaffold image-twigs repo`.

**Task 0.2: Modal app, image and volumes** (`modal_app.py`)
```python
import modal
app = modal.App("image-twigs")
vols = {"/hf": modal.Volume.from_name("twigs-hf-cache", create_if_missing=True),
        "/data": modal.Volume.from_name("twigs-data", create_if_missing=True),
        "/runs": modal.Volume.from_name("twigs-runs", create_if_missing=True)}
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git", "unzip", "wget", "libgl1", "libglib2.0-0")
         .pip_install_from_pyproject("pyproject.toml")
         .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir("configs", "/root/configs")
         .add_local_dir("tests", "/root/tests")
         .add_local_python_source("twigs"))          # must be last
DEV = dict(image=image, gpu="A10G", cpu=4, memory=24576, volumes=vols)      # development
PROD = dict(image=image, gpu="H100!", cpu=4, memory=24576, volumes=vols)    # reported runs

@app.function(**DEV, timeout=1800)
def env_check(): ...   # print torch/cuda/diffusers/transformers versions, GPU name, bf16 support,
                       # assert 'controlnet_block_samples' in inspect.signature(SanaTransformer2DModel.forward).parameters
```
- Run `modal run modal_app.py::env_check`.
- **Gate G0:** the A10G (and, in one short call, the H100) is visible, versions are printed and pinned in `pyproject.toml`, and the `controlnet_block_samples` assert passes. If it fails, bump diffusers to ≥ 0.33 and re-pin.

### Phase 1: Pretrained sanity (PDF §9 "verify pretrained generation and cached reconstruction")

**Task 1.1: Stock generation.** Run `SanaPipeline` at 512 on 8 COCO val captions: (a) defaults (CFG 4.5, 20 steps), (b) CFG 1. Save to `/runs/sanity/`. Look at both by eye. This is the quality reference for D15.

**Task 1.2: Our sampler matches the pipeline** (`tests/gpu/test_sampler_matches_pipeline.py`). Wrap vanilla Sana so it fits the `sample()` interface (no twigs, text-null as the unconditional branch, CFG 4.5). Run it against stock `SanaPipeline` with the same seed and 20 steps:
- (a) `solver="dpm2m"` vs the pipeline's **native** DPM-Solver scheduler;
- (b) `solver="euler"` vs the pipeline with `FlowMatchEulerDiscreteScheduler(shift=3.0)`.

Expect the final latents' relative L2 error < 1e-2 in both cases. This confirms the timestep scale (×1000), the shift map, per-state solver history and the null-prompt path in one test.

**Task 1.3: Text compaction is lossless** (`tests/gpu/test_text_compaction.py`). For 4 captions plus the null prompt, the transformer output with full 300-token embeddings must equal the output with compacted ones (bf16, max abs diff < 2e-3). Also record `L_max` over all train/val captions in Phase 2 and assert ≤ 128.

**Task 1.4: DC-AE round trip** (`tests/gpu/test_vae_roundtrip.py`). On 10 val crops, encode × 0.41407, decode ÷ 0.41407, then check PSNR. Expect mean PSNR > 24 dB (DC-AE f32c32 at 512) and save a side-by-side.

**Gate G1:** stock images look right, 1.2 to 1.4 pass, and PSNR is recorded.

### Phase 2: Data pipeline (PDF §2)

**Task 2.1: COCO acquisition** (`download_coco`, CPU).
- Download `annotations_trainval2017.zip` (captions + instances) and `panoptic_annotations_trainval2017.zip`, then unzip the panoptic JSONs.
- From the nested `panoptic_{train,val}2017.zip`, extract **only** the selected PNGs with `zipfile`.
- Fetch the selected images individually from `http://images.cocodataset.org/{train,val}2017/{id:012d}.jpg` with a 32-thread pool and retries. Verify each JPEG decodes.

**Task 2.2: Split selection** (`twigs/data/coco.py`, `tests/test_coco_maps.py`).
- Category maps: panoptic 133 sorted by COCO id gives contiguous 0..132. Instances 80 sorted by id gives 0..79. Tests assert the counts and spot-check names.
- Eligible images have a panoptic annotation, at least 1 non-crowd instance box after the crop transform, short side ≥ 400 px, and ≥ 5 captions.
- Sample **15,000 train** and **700 val** (debug/pilot/test/reserve) plus **1,000 val KID-reference** images with `random.Random(0)`. The KID set only needs to be RGB-eligible. Sort and save. Test that all sets are disjoint and the files are reproducible.

**Task 2.3: Geometry** (`twigs/data/geometry.py`, `tests/test_geometry.py`).
- `s = 512 / min(H, W)`, `W' = round(W·s)`, `H' = round(H·s)`, offsets `ox = (W'−512)//2`, `oy = (H'−512)//2`.
- RGB uses bicubic + antialias. The panoptic PNG uses **nearest** on the RGB-encoded id map (`id = R + 256G + 256²B`, decoded *before* resizing), followed by the same crop.
- Boxes: `[x,y,w,h] → [x·s−ox, y·s−oy, (x+w)·s−ox, (y+h)·s−oy]`, clipped to [0,512]. Keep a box if the clipped area is ≥ 25% of its scaled area and it is ≥ 2 px in each side. Drop crowd boxes.
- Tests: synthetic boxes on known crops (fully inside, half outside → kept, mostly outside → dropped). A pixel-alignment test paints a marker into image and seg and checks it lands in the same place.

**Task 2.4: Rasterisation and pooling** (`twigs/data/rasterize.py`, `tests/test_rasterize.py`).
- Seg: `cell = (y//32)*16 + x//32`, then `np.bincount(cell*134 + cls_or_133, minlength=256*134)` → `[256,134]`. `valid = counts[:, :133].sum(1)/1024`, `frac = counts[:, :133]/max(validcount, 1)`.
- Box occupancy, numpy reference: per class, draw the union of `[floor(x1):ceil(x2), floor(y1):ceil(y2)]` at 512, then mean-pool 32×32.
- Box occupancy, GPU version (for the training-time condition): broadcast `arange(512)` comparisons per box, scatter-max into `[80,512,512]`, then `avg_pool2d(32)`. The test asserts the GPU and numpy versions agree to 1e-6 on random boxes.
- `seg_cls128`: per 4×4 block of the 512 map, take the most frequent label (void counts as a label). The training-time 64×64 fractions are then the one-hot avg-pool (2×2) of the 128 map. Test: the 64-grid fractions, avg-pooled 4×4, match the exact 16×16 `seg_frac` within 0.05 L1 per cell on real images (this bounds the mode-downsampling error).
- Box GPU rasteriser at **64×64** for conditions (8 px per cell, same broadcast method) and 512 → 16 for targets.
- More tests: a single full-image class gives frac = 1 everywhere; a void-only cell gives valid = 0; two overlapping same-class boxes give the union and not the sum.

**Task 2.5: Depth** (`twigs/data/depth.py`). Run `depth-anything/Depth-Anything-V2-Small-hf` on the 512 crop and resize the output bicubically back to 512. With `lo, hi = quantile(0.02), quantile(0.98)`, set `d = clip((x−lo)/(hi−lo+1e-6), 0, 1)`. Larger values mean nearer, since DA-V2 outputs relative inverse depth. Store full-res for val, plus the area-pooled 64×64 (`depth64`) and 16×16 maps for all. Test: the normalisation of a synthetic ramp is monotone and lands in [0,1].

**Task 2.6: Preprocessing run** (`preprocess_spatial` CPU `.map` over 4 shards, then `preprocess_gpu.map` over 2 shards on A10G).
- **Dry run first:** process 200 images end to end and check outputs and timing before launching the full 15.7k. This costs cents and catches a bad pass before it wastes $2.
- The GPU stage runs DC-AE latents (batch 16, bf16 encoder, fp32 stored), DA-V2 depth, and Gemma for 30,000 train captions (2 per image) + 3,500 val captions (all 5) (batch 64, CHI) plus the null prompt. Compact and pack the embeddings, write safetensors shards to `/data/cache/{train,val}/`, then a merge step concatenates the shards and commits. The KID reference set only needs 512 crops saved as PNG.
- Write `cache_stats.json`: per-class pixel frequency, box counts per image, `L_max`, latent mean/std (expect ≈ 0 / ≈ 1 after scaling), and depth histogram.

**Task 2.7: Alignment check** (`report.py::alignment_sheet`). For 20 random train and 10 val images, render RGB with seg (argmax colour, alpha 0.5), boxes and depth overlays. Also render the **decoded cached latent** with the same overlays, which catches crop and latent misalignment.
- **Gate G2 (human):** look at the sheet and confirm the overlays line up, the void looks sensible, and depth goes near-bright, far-dark.

### Phase 3: Model

**Task 3.1: Modules** (`tests/test_modules.py`). Shape tests for `SmallEnc` and `TwigHead`.

**Task 3.2: TwigModel on a tiny Sana** (`tests/test_twig_model_tiny.py`, CPU). Build `SanaTransformer2DModel(num_layers=20, num_attention_heads=2, attention_head_dim=8, num_cross_attention_heads=2, cross_attention_head_dim=8, cross_attention_dim=16, caption_channels=32, in_channels=32, out_channels=32, sample_size=16)` and adapt the code to `d = 16`. Tests:
1. `test_zero_init_equivalence`: with LoRA added (B = 0) and any conditions or twig states, `v_rgb` equals the vanilla transformer output **exactly** for variants A, B and C.
2. `test_injection_points`: set `inject[1]` (block 9) to a known nonzero map. Record block inputs with pre-hooks. The input to block 9 differs from the baseline by exactly `r9`, while blocks 0 to 8 are unchanged. Same for block 0 (via `patch_embed`) and block 18.
3. `test_absent_modality_is_zero`: with `present = 0` for a modality, changing its value tensor leaves the output unchanged (no clean-label leakage).
4. `test_variant_B_no_feedback`: in B, changing `z_twig` changes `v_twig` but **not** `v_rgb`. In C, it changes both once `inject` is nonzero.
5. `test_feedback_modes`: `inject_evolving=False` in C equals zeroed evolving features. `z_inject` affects `v_rgb` only, and the heads still use `z_twig`.
6. `test_gradient_flow`: after one optimizer step on a random loss, every trainable param group has a nonzero grad (the inject linears get grads despite zero init) and no frozen param has `.grad`.

**Task 3.3: Real-Sana equivalence** (`tests/gpu/test_sana_zero_init_equivalence.py`). Same as 3.2 test 1 on the real 600M model in bf16, exact equality. Also print the trainable parameter counts per variant to `param_counts.json`.

**Gate G3:** all pass.

### Phase 4: Training loop

**Task 4.1: Masking** (`tests/test_masking.py`).
- Over 200k draws, the empty-set rate is 0.10 ± 0.5%. Among nonempty draws, subset-size frequencies are 1/4 ± 0.5%, and all 15 subsets appear with the within-size uniformity expected.
- The partial-masking rate is 0.3 ± 1%, the visible fraction lies in [0.3, 0.9], masks are constant within each 4×4 block of the 64-grid, and box removal keeps ≥ 1 box.
- No nonempty draw has zero visible conditions. Empty draws have every `present = 0` and the null text.
- Absent → `present = 0`, `vis = 0`.
- Determinism: the same generator seed gives identical conditions.

**Task 4.2: Flow pieces** (`tests/test_flow.py`).
- `corrupt` at t = 0 returns x0 and at t = 1 returns ε.
- The target satisfies `z_t + (0 − t)·v* = x0`.
- `sample_t` (shifted) has a median ≈ 0.75 (shift 3 at u = 0.5), lies inside (0,1), and is deterministic under a seed.
- `masked_mse` with zero weight equals 0, and with ones weight equals the mean.

**Task 4.3: Solver oracles** (`tests/test_solvers.py`). With a fake model returning the exact `ε − x0` (a straight-line flow), **both** Euler and DPM-Solver++(2M) recover x0 to 1e-4 for any step count: Euler because the path is linear, and 2M because its x0-prediction is exact and constant. Snapshot `x̂0` equals x0 at every step. Per-state 2M histories are independent: interleaving two states equals solving each alone. `time_grid` starts at 1, ends at 0 and decreases monotonically.

**Task 4.4: Training loop** (`twigs/train/loop.py`, `train` Modal function, `timeout=4h`). Covers the GPU-resident `TrainStore`, the generator bundle, param groups, warmup, clipping, autocast, logging (§5.3), checkpoint/resume and the periodic sample grid.
- Test (local, tiny Sana with a fake 32-image store): a 30-step run resumed from step 15 reproduces the uninterrupted run's losses exactly.

**Task 4.5: Overfit test** (Modal **A10G**, real Sana, variant C, `timeout` 30 min). Train on 16 train images for 400 steps at batch 16 with LR ×1. Expect `L_rgb` to fall well below its step-0 value and each twig loss to drop more than 50%. Sampling those images with all 4 conditions should reproduce the layout recognisably.
- **Gate:** if the overfit fails, stop and debug (§10) before any real run.

**Task 4.6: Smoke and profile** (PDF "first 100 steps"). Run A, B and C for 100 steps each on the full data at batch 32. Record s/step, peak VRAM, loss trends and the injection-norm ratios. Update §1.3 estimates in `docs/compute_log.md`.
- Smoke runs on the **A10G**. Then the **GPU decision (D14, §1.3):** run the same 100 steps once on an H100 (`gpu="H100!"`) and apply the cost-per-step rule. If even the winner projects above $2 per variant for 4k steps, try `torch.compile` on the transformer before anything else. Do not cut steps or batch without asking.

### Phase 5: Generation infrastructure

**Task 5.1: Manifest** (`tests/test_manifest.py`).
- Manifest rows are deterministic and seeds are identical across variants and subsets for an image.
- The bitmask ↔ subset mapping covers all 15 subsets.
- The frozen sha256 is stable.

**Task 5.2: `generate` Modal function.** Input is (checkpoint, manifest shard). It groups rows by (variant, subset, mask_spec) into batches of 16, builds the conditions from the val cache (patch/box masks from `mask_spec`), samples, and decodes. It writes `gen/<variant>[_<feedback>]/<id>_<subset>[_<mask>].png` and `twig_<...>.pt` (final twig states, fp16). Writing is idempotent: it skips existing outputs, so reruns are free.

**Task 5.3: Baseline path.** Frozen Sana with text only: the same loop with a vanilla transformer and no twigs, at CFG 1 and 4.5.

### Phase 6: Main training (PDF §5 and §7)

**Task 6.1:** `modal run --detach modal_app.py::launch_train --configs A,B,C` runs `train.map` on three H100s (or the GPU the Task 4.6 rule picked), 4,000 steps at batch 32 each, matched seeds. Check the spend gate first (§1.3).

**Task 6.2: Training review gate.**
- Compare loss curves for A, B and C: `L_rgb` should be comparable across variants, and B and C twig losses should decrease.
- Check that injection ratios in C rise above ~1e-3 by step 1,000.
- Inspect the debug-split samples at 1k/2k/4k steps.
- Compute held-out val flow loss (fixed t-grid {0.1,…,0.9}, fixed noise) at each checkpoint. Also compute it **conditional vs empty-set** on all-four examples: the gap must be clearly positive, which shows conditions are actually used.
- **Extension rule:** if val `L_rgb` or any val twig loss fell by more than 3% between 2k and 4k, **and** the spend so far is within its gate, train **all** variants to 6,000 steps (resume, ≈ $2.6 total from the reserve) and use 6k everywhere. Otherwise use 4k. Record the decision in `docs/compute_log.md` before looking at any test metric.

### Phase 7: Evaluation

**Task 7.1: Evaluator wrappers and label maps** (`tests/gpu/test_evaluator_ceilings.py`). These run on the real reference RGB of the debug split:
- Mask2Former mIoU vs COCO GT is > 40.
- DETR recall@0.5 vs GT boxes is > 0.5.
- Depth Pro vs DA-V2 has Spearman > 0.6.
- The 133 and 80 label maps are bijective by name.

**Task 7.2: Metrics and bootstrap** (`tests/test_metrics.py`, `tests/test_bootstrap.py`).
- mIoU pooled correctly on hand-built cases, with void and invisible pixels ignored.
- Hungarian box matching is class-aware and one-to-one, and unmatched targets count as misses.
- Depth alignment recovers known `a, b`, and Spearman is invariant to the affine map.
- Bootstrap CI covers the true mean on a synthetic paired normal ~95% of the time (200 reps, loose bounds), and is deterministic under a seed.

**Task 7.3: Debug, then pilot.**
1. Run the debug split end to end (generate → score → report) to shake out plumbing. Use the Euler-50 reference to measure DPM-20's discretisation error.
2. Run the pilot **CFG sweep on A only** and freeze s* in `configs/eval_main.yaml`.
3. Run the pilot comparison: A/B/C at s*, the Euler-20 solver check and the s = 1 track. If the A/B/C ranking flips between DPM-20 and Euler-20, report both solvers in the main run.

The pilot is **exploratory only** and is never pooled with test results.

**Task 7.4: Freeze.** Write `freeze.json`: checkpoint sha256s, the training config hashes, manifest sha256, split files and evaluator model revisions (HF commit hashes). Commit it to git **before** Task 7.5.

**Task 7.5: Main run.** Generate main + baseline + D (feedback interventions) + partial + trajectories with `generate.map` (≤ 4 H100), then `score.map` over output shards. Collect timing on one dedicated container, so nothing else contends for the GPU.

**Task 7.6: Report.** Build all tables, CIs, plots, contact sheets, the preference HTML and the failure inspection (§7.6). Download with `modal volume get` and write `results/README.md`. It must state the outcome against the success criterion honestly (including null or negative results), plus the limitations (16×16 grid, box unions lose instance identity, pseudo-label evaluators, single seed).

### Phase 8: Reserve extensions (paid from the $30 to $50 reserve; ask the user first, and at most one large item)

1. Chained 4M-style static conditioning at matched NFE accounting (≈ $1.5).
2. Twig-count retrains: C_seg, C_depth, C_box on H100 + main eval (≈ $10). Pairs are out of budget.
3. 2 extra seeds on the existing 200 test images (≈ $7).

---

## 9. End-to-end runbook (once the code exists)

```bash
# 0. one-time
modal token set --token-id ... --token-secret ...
modal run modal_app.py::env_check

# 1. sanity + GPU tests
modal run modal_app.py::sanity_generate
modal run modal_app.py::gpu_tests --k "sampler_matches_pipeline or text_compaction or vae_roundtrip"

# 2. data
modal run --detach modal_app.py::download_coco
modal run --detach modal_app.py::preprocess            # spatial (CPU map) then GPU stage
modal run modal_app.py::alignment_sheet && modal volume get twigs-runs checks/alignment ./results/alignment

# 3. model + loop checks
pytest -q                                              # local CPU suite
modal run modal_app.py::gpu_tests --k "zero_init"
modal run modal_app.py::train --config configs/C.yaml --overfit 16 --steps 400
modal run modal_app.py::launch_train --configs A,B,C --steps 100 --tag smoke

# 4. real training (parallel, detached)
modal run --detach modal_app.py::launch_train --configs A,B,C --steps 4000 --tag main

# 5. evaluation
modal run modal_app.py::gpu_tests --k "evaluator_ceilings"
modal run --detach modal_app.py::evaluate --eval-config configs/eval_debug.yaml
modal run --detach modal_app.py::evaluate --eval-config configs/eval_pilot_cfg_sweep.yaml   # A only → set s*
modal run --detach modal_app.py::evaluate --eval-config configs/eval_pilot.yaml
modal run modal_app.py::freeze --eval-config configs/eval_main.yaml && git add freeze.json && git commit -m "freeze main eval"
modal run --detach modal_app.py::evaluate --eval-config configs/eval_main.yaml
modal volume get twigs-runs eval/main/report ./results/main
```

---

## 10. Risk register and debugging playbook

| Symptom | Likely cause | Check / fix |
|---|---|---|
| Our sampler ≠ pipeline (Task 1.2) | timestep not ×1000, t direction flipped, shift not applied, null prompt with CHI | Print `ts[:3]` (should be 1.0, ~0.99, ...). Compare `time_grid` with `FlowMatchEulerDiscreteScheduler(shift=3).sigmas`. |
| `L_rgb` by t-bin flat or huge at small t | `z_t`/target convention mismatch, VAE scale missing | Assert cached latent std ≈ 1. Re-run `test_flow`. |
| Twig loss stuck at its initial value | head reading a stale `_h` (hook not firing), wrong channel layout, targets not centred | Assert `_h` changes per call. Check `x_seg` lies in [−1,1] and its mean is not about −1 everywhere. |
| Images fine at s = 1 but oversaturated or garbled at s* | joint CFG too strong for twigs, or the empty-set branch undertrained | Check the empty-set val loss. Try CFG on RGB only (twigs at s = 1) on the pilot, and apply any change to all variants. |
| Seg twig predicts all background | 133-way fractions are sparse, so the MSE favours −1 | Turn on modest foreground weighting (weight 1 + 2·[frac>0]) for **B and C equally**, and log it. |
| Injection ratio stays ≈ 0 | zero-init linear grads tiny, LR too low for new modules | Check the grad norm of the `inject` group. If it is still near zero after 300 steps, init the inject weights with N(0, 1e-4) instead of zeros (re-run Task 3.3 tolerance-based) for B and C equally. |
| A ignores spatial conditions | undertrained adapters | Check the val-loss slope (Phase 6 rule). Compare loss on all-four subsets vs text-only subsets: if they are equal, conditioning is unused. Propose a matched longer run to the user. |
| Gradient domination by twig losses | 0.25 weights too high | §5.4 rule (per-loss grad scale). |
| Ceiling metrics near zero | evaluator label-map bug | Task 7.1 tests. Never trust a metric without its ceiling. |
| Box condition ≠ box target with all boxes | GPU vs numpy rasteriser mismatch | `test_rasterize` equivalence. |
| Clean-label leakage | an unprovided modality's clean map reaching fixed conds | `test_absent_modality_is_zero`, plus a code review of `masking.build` (only `present` modalities are read). Note: the noisy *evolving* twig states being GT-derived at train time is by design (joint diffusion). At inference they start from pure noise. |
| Modal job killed / preempted | timeout, preemption | `--detach`, retries, resume from the last checkpoint, idempotent generation. |
| Volume reads see stale data | missing `commit`/`reload` | Every writer commits and every reader reloads (lint by grep in review). |
| Costs creep | runaway `.map` | `max_containers ≤ 4`, $50 workspace spend limit, spend gates (§1.3), `modal app list` / `modal app stop image-twigs`. |

---

## 11. Definition of done

- [ ] All local and GPU tests pass, and G0 to G3 are signed off (including the human alignment check).
- [ ] A, B and C are trained with matched data, masks, seeds and steps. Checkpoints at 1k/2k/4k(/6k) are on the volume and hashed in `freeze.json`.
- [ ] s* (CFG) is chosen on the pilot with A only and frozen. The DPM-20 vs Euler-20 solver check is reported.
- [ ] 9,000 main outputs plus the baseline, D interventions, partial-masking and trajectory runs are generated from a frozen manifest.
- [ ] Total compute logged in `docs/compute_log.md`: core ≤ $30 (≈ 12 GPU-h), never above the $50 workspace cap, every spend gate respected.
- [ ] Per-image CSV, per-subset summaries with paired bootstrap CIs, evaluator ceilings, KID, timing/VRAM/NFE and parameter counts are produced.
- [ ] Contact sheets, trajectory plots, the preference HTML and the failure write-up are produced.
- [ ] `results/README.md` states the B-vs-C outcome on every subset, with negative results included, and lists all deviations from the PDF (§0) and limitations.

## 12. Rough schedule

| Day | Work |
|---|---|
| 1 | Phase 0 and 1 (bootstrap, sanity, GPU equivalence tests) |
| 2 | Phase 2 (data, preprocessing, alignment gate) |
| 3 | Phase 3 and 4 (model wrapper, tests, loop, overfit, smoke) |
| 4 | Phase 5 and 6 (generation infra, parallel A/B/C training, review gate) |
| 5 | Phase 7 (ceilings, debug/pilot, freeze, main eval, report) |
| 6+ | Phase 8 optional extensions |
