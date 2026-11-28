#!/bin/bash
# Slurm account: export SBATCH_ACCOUNT=<your-account> before sbatch (sbatch reads it from the environment).
#SBATCH -p u22
#SBATCH -w node08
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch -J <name> scripts/turing/run.sh <twigs.cli subcommand and args...>   (max 2 concurrent jobs)
set -euo pipefail
ROOT=/scratch/$USER/twigs
export HF_HOME=$ROOT/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
. $ROOT/venv/bin/activate
cd $HOME/twigs
echo "job=$SLURM_JOB_ID name=$SLURM_JOB_NAME host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} start=$(date --iso-8601=seconds)"
echo "git=$(cat $HOME/twigs/GIT_SHA 2>/dev/null || echo unknown) args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 > $HOME/twigs/logs/gpu-$SLURM_JOB_ID.csv &
MON=$!
python -m twigs.cli --data $ROOT/data --runs $ROOT/runs "$@"
kill $MON || true
echo "end=$(date --iso-8601=seconds)"
