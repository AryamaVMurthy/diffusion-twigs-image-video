#!/bin/bash
# Slurm account: export SBATCH_ACCOUNT=<your-account> before sbatch (sbatch reads it from the environment).
#SBATCH -p u22
#SBATCH -w node08
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=twigs-stage
#SBATCH --output=logs/%x-%j.out
# Move ~/twigs_stage/<sub> into node-local scratch, then free /home.  Usage: sbatch stage_in.sh <dest-subdir: data|runs>
set -euo pipefail
DEST=/scratch/$USER/twigs/${1:-data}
mkdir -p "$DEST"
rsync -a "$HOME/twigs_stage/" "$DEST/"
du -sh "$DEST"/*
rm -rf "$HOME/twigs_stage"
echo "staged into $DEST at $(date --iso-8601=seconds)"
