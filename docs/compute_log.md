# Compute log

All compute on Modal. Rates (from `modal billing rates`): A10G $1.10/h, H100 $3.95/h, CPU $0.0473/core-h, memory $0.008/GiB-h.

## Measured throughput (Task 4.6, variant C, batch 32, 100 steps)

| GPU | s/step | $/step | Notes |
|---|---|---|---|
| A10G (24 GB) | 1.26 | 0.000385 | gradient checkpointing on (auto, <40 GB) |
| H100 80 GB | 0.185 | 0.000203 | no checkpointing, 21.5 GB peak |

Decision rule: the H100 is 1.9× cheaper per step and 6.8× faster, so all reported runs (main A/B/C training, main eval, timing) use the H100. Development stays on the A10G.

## Spend gates (cumulative compute, from `modal billing summary`, "Ephemeral Apps")

| After | Gate | Actual |
|---|---|---|
| Phase 2 (data: COCO + preprocessing) | ≤ $4 | ≈ $1.2 |
| Phase 4 (GPU checks, overfit ×2, smoke on both GPUs) | ≤ $10 | $2.18 |
| Phase 6 (A/B/C training to 6k incl. extension) | ≤ $18 | ≈ $8 |
| Phase 7.5 (main eval + timing + reports) | ≤ $25 | $15.45 |
| Follow-up (B_sg/C_sg training + eval) | ≤ $30 core | **$22.73 final** (all credits, $0 billed) |

## Decisions recorded before any test metric

- D20, twig heads predict x0 (x-prediction with v-loss). The PDF-style heads (direct v from a 64-ch encoding of the noisy state) plateaued at L ≈ 1.0 (= Var ε) for seg (133 ch) and box (80 ch) in the overfit run: a 64-channel bottleneck cannot carry 133 independent noise channels. With x0 heads and v̂ = (z_t − x̂0)/max(t, 0.05), the overfit seg loss fell 3.96 → 0.08 and box 3.82 → 0.06. Applies to B and C identically.

- s* rule (fixed before computing the sweep KIDs): the sweep's adherence-only mean rank chose 4.5 = the top of the grid. Because joint CFG visibly oversaturates seg-only outputs already at s=3 in the debug run, the realism term from the plan is restored: s* = the best adherence mean rank among scales whose KID (variant A, 350 pilot outputs vs 1,000 real val crops) is ≤ 1.25 × the lowest KID in the sweep.
- s* = 3.0. Sweep KID: s=1 0.0205, s=2 0.0075 (best), s=3 0.0085 (1.14×), s=4.5 0.0105 (1.40×, excluded). Adherence mean rank (depth-sign-corrected): 4.5 1.58, 3.0 1.75, 2.0 2.67, 1.0 4.00. Best eligible = 3.0.
- Phase 6 extension rule fired (B val twig losses fell 9–47% between 2k and 4k): A/B/C resumed to 6,000 steps; 6k checkpoints are the reported ones. The CFG sweep used A@4k (exploratory only).
- Evaluator bug found by the debug run and fixed before any test metric: HF Depth Pro `predicted_depth` is already inverse depth; the extra 1/x gave Spearman ≈ −0.92. Debug and sweep depth metrics were rescored from the saved PNGs.

- Follow-up (decided after the main result, before its own evaluation): stop-gradient twig heads (B_sg, C_sg), because B < A showed the twig losses interfering with the RGB trunk. Same data/seeds/steps/s*/test set; frozen in results/followup/freeze.json.
- Workspace: all Modal work ran in one dedicated workspace, pinned per command with `MODAL_PROFILE`, so a change of the default local profile mid-run could not redirect jobs.
