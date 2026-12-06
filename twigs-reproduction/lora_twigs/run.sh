#!/usr/bin/env bash
# Pilot: Twigs vs CFG diffusion for property-conditioned LoRA generation on Qwen3.5-2B (ada, 4x2080Ti).
# Fixed run command:  bash lora_twigs/run.sh
set -euo pipefail
cd "$(dirname "$0")"
report() { printf '::orx:: %s\n' "$1"; }
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

N_LORA=${N_LORA:-640}; ITERS=${ITERS:-20000}
SCR=/scratch/$USER; mkdir -p "$SCR"
CACHE=$HOME/lora_twigs_cache            # shared FS: zoo is reused by child experiments
ZOO=$CACHE/zoo_q35_2b_r4_qv_l4_n$N_LORA; mkdir -p "$ZOO"
OUT=$SCR/twigs_out_${ORX_RUN_ID:-manual}; mkdir -p "$OUT"
NG=$(python3 -c "import os;print(len([d for d in os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',') if d]))" 2>/dev/null || echo 1)
echo "host=$(hostname) gpus=$NG CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} zoo=$ZOO out=$OUT"

report '{"phase":"setup"}'
# staging per ~/ADA_STAGING.md option C: copy inside the job to node-local scratch (rsync skips if already staged)
REV=15852e8c16360a2fea060d615a32b45270f8a8fc
SRC=/share1/$USER/models/Qwen3.5-2B
MODEL=$SCR/models/Qwen3.5-2B-$REV
if [ -r "$SRC/.download-complete" ]; then
  mkdir -p "$MODEL" && rsync -aL --partial "$SRC/" "$MODEL/" && touch "$MODEL/.staged-${SLURM_JOB_ID:-x}"
else  # /share1 not mounted on compute nodes: wait for login-node staging (ADA_STAGING.md option A)
  echo "waiting for login-node staging of $MODEL (job ${SLURM_JOB_ID:-?} on $(hostname))"
  for i in $(seq 1 360); do ls "$MODEL"/.staged-* >/dev/null 2>&1 && break; sleep 10; done
  ls "$MODEL"/.staged-* >/dev/null 2>&1 || { echo "model not staged after 60 min"; exit 1; }
fi
export TMPDIR=$SCR/lora-twigs-runtime-${SLURM_JOB_ID:-x}; mkdir -p "$TMPDIR"
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=$SCR/uv-cache
VENV=$SCR/venv-lora-twigs
if [ ! -f "$VENV/.ok" ]; then
  uv venv -q --python 3.11 "$VENV"
  uv pip install -q --python "$VENV/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu126 "torch==2.7.1" "transformers>=4.57" "datasets>=3" accelerate
  touch "$VENV/.ok"
fi
PY=$VENV/bin/python
$PY -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

DATA=$CACHE/data.json
[ -f "$DATA" ] || $PY prep_data.py "$DATA"

report '{"phase":"zoo"}'
pids=()
for g in $(seq 0 $((NG-1))); do
  CUDA_VISIBLE_DEVICES=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | cut -d, -f$((g+1))) \
    $PY lora_zoo.py --model "$MODEL" --data "$DATA" --out "$ZOO" --n $N_LORA --shard $g --nshards $NG > "$OUT/zoo_$g.log" 2>&1 &
  pids+=($!)
done
touch "$OUT"/zoo_0.log; tail -n +1 -F "$OUT/zoo_0.log" --pid=${pids[0]} &
for p in "${pids[@]}"; do wait $p || { echo "zoo shard failed"; tail -30 "$OUT"/zoo_*.log; exit 1; }; done
echo "zoo size: $(ls $ZOO/lora_*.pt | wc -l)"

report '{"phase":"train"}'
# 3 generators x 2 seeds; each GPU runs its queue sequentially (two models do not fit one 11GB card)
JOBS=("twigs 0" "cfg 0" "twigs 1" "cfg 1" "joint 0" "joint 1")
gpu_of() { echo "${CUDA_VISIBLE_DEVICES:-0}" | cut -d, -f$(( $1 % NG + 1 )); }
run_queue() {  # $1=stage(train|eval) $2=gpu slot
  for k in "${!JOBS[@]}"; do
    [ $((k % NG)) -eq $2 ] || continue
    set -- $1 $2 ${JOBS[$k]}
    if [ "$1" = train ]; then
      CUDA_VISIBLE_DEVICES=$(gpu_of $k) $PY twigs_lora.py --zoo "$ZOO" --out "$OUT" --method $3 --seed $4 \
        --iters $ITERS --rank $k > "$OUT/train_$3_$4.log" 2>&1 || return 1
    else
      CUDA_VISIBLE_DEVICES=$(gpu_of $k) $PY eval_gen.py --ckpt "$OUT/$3_s$4.pt" --model "$MODEL" --data "$DATA" \
        --zoo "$ZOO" --out "$OUT/eval_$3_$4.json" --rank $k > "$OUT/eval_$3_$4.log" 2>&1 || return 1
    fi
  done
}
pids=(); touch "$OUT"/train_twigs_0.log
for g in $(seq 0 $((NG-1))); do run_queue train $g & pids+=($!); done
tail -n +1 -F "$OUT/train_twigs_0.log" --pid=${pids[0]} &
for p in "${pids[@]}"; do wait $p || { echo "train failed"; tail -30 "$OUT"/train_*.log; exit 1; }; done

report '{"phase":"eval"}'
pids=(); touch "$OUT"/eval_twigs_0.log
for g in $(seq 0 $((NG-1))); do run_queue eval $g & pids+=($!); done
tail -n +1 -F "$OUT/eval_twigs_0.log" --pid=${pids[0]} &
for p in "${pids[@]}"; do wait $p || { echo "eval failed"; tail -30 "$OUT"/eval_*.log; exit 1; }; done
grep -h VAL "$OUT"/train_*.log; grep -h SUMMARY "$OUT"/eval_*.log

report '{"phase":"summary"}'
$PY summarize.py "$OUT" "$ZOO"
mkdir -p "$CACHE/results/${ORX_RUN_ID:-manual}"; cp "$OUT"/*.json "$OUT"/*.log "$OUT"/*.pt "$CACHE/results/${ORX_RUN_ID:-manual}/"
