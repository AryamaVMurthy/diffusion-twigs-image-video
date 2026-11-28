# Twigs Integration Plan (R5): loops, feedback and theory for both tracks

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Every experiment row is pre-registered in `docs/autoresearch_ledger.md` before it runs.

**Goal:** Put the Diffusion Twigs ideas (co-evolving property "stems", trunk↔stem feedback loops) back at the centre of the project. Do it for both the image model (best: H6) and the video editor (best: Wan W1 + dual guidance). Test continuous and discrete loops end to end, and derive and test theoretical predictions about when twig feedback can help.

**Architecture:** The trunk is the image or video latent. Stems are coarse property states (image: segmentation and depth; video: the moved object's target silhouette), predicted by stop-gradient heads. Two loop types feed them back:
- **Continuous loop:** the stems' noisy co-evolving states are injected as features (paper-faithful).
- **Discrete loop:** stem estimates are converted into a condition the trunk already uses well. For images that is a class-list prompt through the text encoder; for video it is a mask condition.

Both loops get a guidance scale, which the paper lacks.

**Tech stack:** Existing `twigs` codebase (Sana-0.6B TwigModel with variants A/B/C, `twig_stopgrad`, interventions; Wan 2.1 VACE editor W1), Turing node08 (4× L40S), the same evaluators and bootstrap.

**Hard constraint (user, 27 Nov):** **bounding boxes are removed everywhere.**
- Image conditions are {text, segmentation, depth}, giving 7 subsets (bits 1–7).
- Video change conditions are {mask, pose, text}, giving subsets 1, 4, 8, 9, 5, 12, 13. "All" is now 13.
- No box twig, no box condition, no box metric in new results.

---

## 1. What the Diffusion Twigs paper actually does (arXiv 2410.24012, NeurIPS 2024)

Read in full on 27 Nov.

| Element | Paper | What we take |
|---|---|---|
| Trunk / stems | Trunk y_s (graph structure) with forward SDE dy_s = f_s dt + g_s dw. Stems y_i (properties) with dy_i = f_p(y_i, y_s, t) dt + g_p dw. Stems depend on the trunk. | Trunk = image/video latent. Stems = coarse seg/depth (image) and target silhouette (video). |
| Factorisation | p_t(y_s, y_1..k) = p_t(y_s) ∏ p_t(y_i \| y_s) (conditional independence of stems given trunk) | Same. We test the assumption (seg vs depth stem errors given the image). |
| Score | s_θ(y_s, {y_i}, y_C) + Σ_i s_φi(y_i, y_s, y_C), trained jointly with one loss (Eq. 9) | Our variant C (stem heads on trunk features, stem states injected into the trunk) is this, with x0-parameterised stems (D20). |
| Loop guidance | Algorithm 2: at each step compute trunk and stem scores from the same current state, then update all of them (Langevin step, size α). The "loop" is the trunk↔stem information exchange through the shared state. | Joint ODE over trunk and stems (Stage 1 sampler). New: a **scale** on the loop, and a **discrete** loop. |
| Conditioning | Context y_C is fed to every network. Conditioned stems use p(y_c \| y_s, y_c). No guidance weight, no clamping. | Supplied modalities = y_C. Unsupplied stems are generated. |
| Theory | None beyond the factorisation and reverse-SDE derivation. No theorem, no ablation of loop on/off. The paper says images and audio are future work. | Our §3 propositions and their tests are new. |

## 2. What we already know (Stage 1, Stage 2 and R4)

1. **Stage 1:** C (continuous feedback) = B (heads only) on every metric. Feedback off hurts C (it depends on it), but shuffled states barely matter and **oracle states give no gain** in the all-four subset.
2. **H6:** routing the supplied classes as words through the text encoder gave mIoU +37% and hallucination −25%. The gain is concentrated in subsets **without a caption**.
3. **R4 video:** W1 keeps identity but under-applies the change (copy-source mode) on mask/pose/text.

## 3. Theory: when can twig feedback help? (to be written up as `docs/twigs_theory.md`)

Notation: x0 is the clean trunk, x_t = (1−t)x0 + tε the noisy trunk, c the supplied conditions, y0 a stem (property) and y_t its noisy state. Optimal denoisers are posterior means; the MSE statements hold for the x0-prediction loss.

**Proposition 1 (redundancy of supplied stems).** If y0 = f(c) (the stem's modality is supplied) and the stem noise ε_y is independent of (x0, ε, c), then E[x0 | x_t, y_t, c] = E[x0 | x_t, c] for all t.
*Proof.* y_t = (1−t)f(c) + tε_y is a function of c and of independent noise, so p(x0 | x_t, y_t, c) = p(x0 | x_t, c). ∎
*Prediction P1:* continuous feedback cannot improve a well-trained trunk on subsets that supply the stem's modality. Stage 1's null oracle result is an instance.

**Proposition 2 (value of an unsupplied stem).** If y0 is not a function of c, the reduction in Bayes x0-MSE from also observing y_t is
Δ(t) = E‖E[x0|x_t,y_t,c] − E[x0|x_t,c]‖² ≥ 0 (law of total variance).
Δ(t) → 0 as t → 0 (x_t already reveals x0) and as t → 1 (y_t carries no information about y0). So Δ peaks at intermediate t.
*Prediction P2:* the value of the true stem is largest mid-trajectory. We measure it directly as the x0-MSE drop when **oracle** stem states are injected, per subset and per t.

**Proposition 3 (data processing: self-feedback adds no information).** If the fed-back stem is computed from the trunk's own state, ŷ = g(x_t, c), then E[x0 | x_t, c, ŷ] = E[x0 | x_t, c]. The same holds along the deterministic ODE, whose flow map is invertible.
*Consequence:* the twig loop cannot help the Bayes-optimal denoiser. It can only help a **capacity- or pathway-limited** one. There are two mechanisms:
- (a) **Routing.** Information the trunk already has, but reads poorly from one pathway (coloured class maps), is re-expressed in a pathway it reads well (words through the text encoder). This is the H6 mechanism.
- (b) **Amortised computation.** Recurrence across steps gives the network extra effective depth, as in self-conditioning.

*Prediction P3:* a **discrete loop through the text pathway** (stem → class list → prompt) helps more than the continuous feature loop, and its gains appear where H6 cannot build a list (no seg supplied).

**Proposition 4 (error tolerance of the loop).** Suppose the trunk's velocity uses a stem input and is L-Lipschitz in it. Feeding an estimate ŷ_t instead of y_t changes the sampler's path measure by at most
KL ≤ ½ ∫ g(t)⁻² L² E‖ŷ_t − y_t‖² dt (Girsanov, as in Chen et al. 2023).
*Prediction P4:* the benefit of the loop is a trade-off between routing gain and stem error. A **loop guidance scale** w (v + w·(v_loop − v_noloop)) and a loop **start time** should have an interior optimum that moves later when stem error is high early. We measure stem error vs t and the metric vs (w, start time).

**Proposition 5 (discrete loop convergence).** The image loop updates the class list as a union, L_{k+1} = L_k ∪ Φ(ŷ_k), over a finite vocabulary V. It is monotone and therefore reaches a fixed point after at most |V| changes; in practice ≤ 3 loop points. With per-class twig precision p, the expected number of wrong classes added is (1−p)|L|. These turn into hallucinated area, which we measure.

## 4. Methods

### 4.1 Image track (trunk = Sana latent; stems = seg 16×16×133 class fractions, depth 16×16)

| ID | Training | Sampling | Purpose |
|---|---|---|---|
| **H6nb** | H6 recipe, boxes never supplied | plain | No-box baseline |
| **T-B** | H6nb + stop-gradient seg/depth stem heads (B_sg) + **list dropout**: on subsets without seg, append the GT seg class list with p = 0.5 | discrete loop on/off | Stems without continuous feedback. List dropout teaches the trunk to accept a list it will later get from the twig. |
| **T-C** | T-B + continuous feedback (variant C, stop-gradient): stem states injected at blocks 0/9/18 | continuous loop on/off/shuffled/oracle × discrete loop on/off × loop scale w | Paper-faithful co-evolution plus our loops |

**Discrete loop (new sampling code).**
1. At loop points k ∈ {K1, K2, K3}, for example steps 6, 10 and 14 of 20, read the seg stem's x̂0.
2. Compute class fractions over valid cells and keep classes with fraction ≥ τ (τ = 0.03 by default, swept {0.01, 0.03, 0.06}).
3. Build "a photo containing: …" with the H4 template, encode it with Sana's Gemma path exactly as the cached class texts, and append it to the caption keys (H6 rule) or use it as the prompt when there is no caption.
4. Only on subsets without a supplied seg map. With seg supplied, the list is already exact (Prop. 1).

Controls:
- **oracle list** (GT classes): the upper bound;
- **shuffled list** (another image's twig list): does content matter?;
- **step-0 list** (single update): does refinement matter?;
- **no loop**.

**Continuous loop scale.** v = u + s·(v_c,on − u) + w·(v_c,on − v_c,off), with w ∈ {0, 0.5, 1}, where "off" means injection disabled. This costs one extra forward per step.

**Subsets:**
- Screening: 150 **reserve** images × 7 subsets.
- Confirmation: 200 test images × 7 subsets.
- Primary subsets for the discrete loop: text (1), depth (4), text+depth (5).

**Metrics:** mIoU against the GT seg (also on subsets without seg, as a layout-realism measure), hallucinated area, VLM legibility, CLIP, depth RMSE/ρ, KID. **No box metrics.**

### 4.2 Video track (trunk = Wan latent clip; stem = target silhouette at 64×64)

| ID | What | Purpose |
|---|---|---|
| **W1nb eval** | W1 + dual 1.5 on subsets {1, 4, 8, 9, 13} (no boxes) | Baseline under the new condition set |
| **V-D** (discrete loop) | Train a stop-gradient silhouette twig head (dilated CNN) on frozen W1's x̂0 (plus source latent, source mask, pose extent, region R). At loop steps the predicted silhouette is fed back **as a supplied mask condition**, which is the editor's strongest pathway: routing, Prop. 3a. | Twig-driven commitment for pose/text edits |
| **V-D controls** | pred / shifted-pred / oracle (GT mask) / none | Content matters? Upper bound? |
| **V-G** (loop guidance) | v + w·(v(ctx with twig mask) − v(ctx without)), w ∈ {0.5, 1, 2} | Scale on the loop (Prop. 4) |
| **V-C** (continuous, paper-faithful) | LoRA fine-tune of W1 with a co-evolving noisy silhouette stem: the stem state is encoded into extra VACE control channels, and a stop-gradient stem head reads the transformer output. Joint ODE over (clip, stem). | Continuous co-evolution for video |
| **V-W2** | Combine the best loop with W2 (region-weighted loss) if W2 wins | Stack independent fixes |

*Prediction P5 (Prop. 1):* V-D/V-C give no gain when a mask is supplied (subsets 1, 9, 13) and help on pose (4) and text (8).

### 4.3 Measurements for the theory

| Measurement | How | Tests |
|---|---|---|
| Δ(t) | Image: on reserve, x0-MSE of the T-C trunk with **oracle** vs **own** vs **no** stem injection, per subset and t ∈ {0.2, …, 0.9} | Props 1 and 2 |
| Stem error vs t | Seg stem class precision/recall and depth RMSE vs t. Video: silhouette IoU vs t (the twig validation already logs this). | Prop. 4 |
| Error tolerance | Inject Gaussian error of increasing size into the stem state; plot the metric drop vs ‖ŷ − y‖² | Prop. 4 (linear regime) |
| Conditional independence | Correlation of seg-stem and depth-stem errors given the image | Paper assumption |
| Routing vs feature | T-C continuous loop vs discrete loop on seg-absent subsets | Prop. 3 |

## 5. Tasks and files

**Phase 0: remove boxes (code, tests).**
- `twigs/config.py`: `mods: [text, seg, depth]` (default keeps the old behaviour for old configs) and `list_dropout: 0.0`.
- `twigs/data/masking.py::sample_spec`: draw subsets only over `mods`, so box is never present. `class_text_source`: never return 2 (box list) when box is excluded.
- `twigs/edit/train.py::sample_present`: an `allowed` mask (no box bit) for the editor and twig training.
- Eval CLI: default subsets become `[1..7]` (image) and `[1, 4, 8, 9, 13]` (video).
- Tests: presence never includes box; class source never box; subsets valid.

**Phase 1: image trainings** (configs `H6nb.yaml`, `TB.yaml`, `TC.yaml`; 6k steps, batch 32).
- List dropout in `twigs/train/loop.py` (class_src = 1 on seg-absent rows with p = 0.5).
- Gate: the training loss falls as for H6; stem validation loss logs.

**Phase 2: image discrete loop.**
- `twigs/sample/loop.py`: `class_list_from_stem(x0_seg, valid, tau)` and an online text encoder (Gemma via Sana's `encode_prompt`, identical to the cache).
- `sample()` gets `loop_points`, `loop_fn`, `loop_w`.
- Eval-spec keys: `loop: {points, tau, mode: pred|oracle|shuffled|step0}`, `loop_w`.
- Tests: the class list is identical to the cached GT list when given the GT seg as stem; the online encoding matches the cached embedding.

**Phase 3: theory measurements** (`scripts/twig_theory.py`, a reserve-split CPU/GPU job) and `docs/twigs_theory.md`.

**Phase 4: video.**
- Silhouette twig `twigs/wan/twig.py` (box raster removed; uses the pose extent only).
- `wan_twig_train` CLI and an eval hook (`twig`, `twig_mode`, `twig_steps`, `twig_w`).
- V-C, if V-D shows the silhouette is useful.

**Phase 5: report.** Ledger rows, `RESULTS_v2.md` R5 section, and the artifact gets a "Twigs" section with loop viewers (twig state over steps).

## 6. Compute schedule (4× L40S)

| When | GPU 1 | GPU 2 | GPU 3 | GPU 4 |
|---|---|---|---|---|
| Night 27→28 | H6nb train | T-C train | W2 train (running) → V-D twig head train | W1 motion evals (running) → T-B train |
| 28 morning | Image screens on reserve (loops, controls, w) | Theory measurements | V-D eval (subsets 4, 8, 13) | W1nb + W2 eval |
| 28 afternoon | Test confirmation of the best image loop | V-C fine-tune (if V-D positive) | DAVIS confirmation of the best video loop | Report sheets |

## 7. Pre-registered success criteria

- **Image discrete loop:** on text-only/depth-only/text+depth (reserve, paired), mIoU ↑ and hallucinated area ↓ vs T-B without the loop, legibility and CLIP not lower (−0.02/−0.2 tolerance). The shuffled-list control must not show the same gain.
- **Image continuous loop:** T-C vs T-B. Prop. 1 predicts no gain on seg-supplied subsets; any gain must appear on seg-absent subsets.
- **Video discrete loop:** pose and text subsets, mask IoU ↑ and VLM change_done ↑ vs W1 + dual, identity within −0.03. Mask-supplied subsets unchanged (P5).
- **Theory:** Δ(t) is ≈0 on seg-supplied subsets and > 0 with an interior peak on seg-absent subsets. The loop optimum (w, start) lies in the interior.

---

## 8. 14-hour execution schedule (27 Nov 22:30 → 28 Nov 12:30 IST)

**Principles:**
- **Screens are small and fast.** Image screens: 150 reserve images × only the relevant subsets, ≤ 45 min each. Video screens: the relevant subsets, YT-VOS test, ≤ 1 h.
- **New trainings are short.** ≤ 1,000–1,500 steps for video twigs and LoRA warm starts, and 40 min (6k steps) for image models.
- **Full runs only for methods that passed a screen.** Image: full test, 200 × 7 subsets. Video: DAVIS confirmation plus the full YT-VOS test.
- **Theory runs in parallel** in a subagent: formal results plus CPU toy experiments (`docs/twigs_theory_ext.md`).

| Block (IST) | Image track | Video track | Gate |
|---|---|---|---|
| 22:30–23:30 | Read the T-C screen (continuous loop, w, shuffled), the T-B screen (class-list loop + oracle/shuffled lists) and the TC2 screen (fixed loop, τ sweep) | Silhouette twig finishes → **V-D screen**: text, pose, pose+text, plus a mask control. Variants: W1+dual, twig loop, shifted twig, oracle mask, twig w = 1. Split over 2 GPUs. | Image: is any discrete loop ≥ baseline on seg-absent subsets? |
| 23:30–00:30 | Read the **T-R** screen (twig → seg-condition routing; shuffled; early) | Read the V-D screen (twig loop vs W1 on pose/text) | Choose image and video candidates |
| 00:30–03:00 (iteration 2) | **Loop-aware training (T-L):** train T-B where seg-absent rows sometimes receive the model's *own* stop-gradient twig layout as a partial seg condition (the Twigs training loop with feedback), so the trunk learns to use imperfect twig maps. 40 min train + 30 min screen. Tune conf/points/erode for the winner. | If V-D helps: tune steps and w, and train a **loop-aware W1** (1,000 steps, mask-free rows see the twig silhouette as their mask hint). If V-D doesn't help: the continuous co-evolving silhouette stem (V-C) at 1,500 steps. | Pick final methods by 03:00 |
| 03:00–08:00 (full runs) | Full test (200 × 7): H6nb vs the best twig method (+ its shuffled control) with the VLM judge | DAVIS (96) + YT-VOS full: W1+dual vs the best twig method | Pre-registered bars (§7) |
| 08:00–11:00 | Sheets: twig layout over steps, the routed condition, outputs vs baseline | Sheets: twig silhouette over steps, outputs | — |
| 11:00–12:30 | RESULTS_v2 R5 section, ledger, report artifact "Twigs" section, theory write-up merged | | Final summary |
