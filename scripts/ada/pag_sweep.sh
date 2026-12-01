#!/usr/bin/env bash
# PAG guidance-scale sweep on 16 test ids. s=3 (the latent-space default) diverges on pixel-space PixelDiT.
set -euo pipefail
for s in 0.25 0.5 1 2; do
    out="$HOME/twigs-pag-sweep/s$s"; mkdir -p "$out"
    cp -n "$HOME/twigs-tb-guidance/pixeldit_presence.pt" "$out/"
    echo "::orx:: {\"phase\":\"generate\",\"step\":0,\"of\":4}"
    TB_OUT="$out" TB_GUID_ARMS=pag TB_GUID_SCALE=$s bash scripts/ada/tb_gen1.sh guidance 16
done
echo "sweep done"
