#!/bin/bash
# Slurm account: export SBATCH_ACCOUNT=<your-account> before sbatch (sbatch reads it from the environment).
#SBATCH -p u22
#SBATCH -w node08
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# CPU-only twigs.cli job (data fetching/export). Usage: sbatch -J <name> scripts/turing/run_cpu.sh <subcommand ...>
set -euo pipefail
ROOT=/scratch/$USER/twigs
export HF_HOME=$ROOT/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
. $ROOT/venv/bin/activate
cd $HOME/twigs
echo "job=$SLURM_JOB_ID name=$SLURM_JOB_NAME host=$(hostname) start=$(date --iso-8601=seconds)"
echo "git=$(cat $HOME/twigs/GIT_SHA 2>/dev/null || echo unknown) args=$*"
python -m twigs.cli --data $ROOT/data --runs $ROOT/runs "$@"
echo "end=$(date --iso-8601=seconds)"
