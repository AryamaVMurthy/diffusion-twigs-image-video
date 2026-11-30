# Frozen Sana and PixelDiT presence-twig comparison

The paired comparison uses the existing 200-image COCO test split at 512 px. It
trains one class-presence head per frozen backbone, using the same examples,
empty condition, target, loss, 15,000 updates, and global batch size of 32.
The heads read Sana's 16×16 pre-projection grid and PixelDiT's 32×32 final patch
grid. Head input widths follow the backbone. Each generation uses 20 DPM-Solver++
steps, CFG 3 after feedback, and feedback after steps 6, 10, and 14 in zero-based
indexing. Shuffle swaps the lists of two fixed test IDs at each loop point.

The evaluated arms are no loop, Bernoulli read, threshold 0.5, shuffled
Bernoulli, and the COCO class-list oracle. The output includes raw generations,
per-image scores, per-arm KID with the same 1,000 real crops, and paired deltas
with respect to each backbone's own no-loop arm. The interaction subtracts the
Sana loop delta from the PixelDiT loop delta. This compares released checkpoints
as complete backbones, including their native text conditioning and readout
features.

Use one Ada allocation in partition `u22`, node constraint `2080ti`, GRES
`gpu:4`, one task, 16 CPU cores and 40 GB host RAM. The entry point is
`bash scripts/ada/frozen_presence.sh`. The script installs its environment on
node scratch and rebuilds the frozen COCO split if a prepared copy is absent.
`TWIGS_COCO` can point to a prepared COCO root. The split hash is checked before
training. `TWIGS_OUTPUT` defaults to a directory inside the run workspace.

`--setup-only` installs packages and checks imports without needing an
allocation. The regression tests use synthetic tensors and run on CPU.

The independent checkpoint check is
`python -m scripts.ada.frozen_presence preflight-pixeldit`. Set
`PIXELDIT_WEIGHTS` to the verified local checkpoint to use it directly. This
checks strict weight loading, the RGB-velocity output, and the patch readout
using synthetic CPU inputs.
