#!/usr/bin/env bash
# Predictive feature caching for the Twigs sampler: correctness, calibration, speed/quality sweep.
# Sampling only - no training. Uses the checkpoint from run 52c9f810 (QM9 Twigs warm-started from JODO).
set -euo pipefail
cd "$(dirname "$0")/../1_reproduction"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
report() { printf '::orx:: %s\n' "$1"; }

# The reference checkout was archived to /share1 and removed from home on 2026-11-28, and /share1
# is not mounted on ADA compute nodes. So: QM9 data and the EGNN property evaluators were restored
# to ~/twigs-ref (visible everywhere, 130 MB), and the Python environment is rebuilt on node-local
# scratch from the pinned freeze file. Home is near quota, so nothing large is written there.
ref="$HOME/twigs-ref"
freeze="$ref/environment-freeze.txt"
data="$ref/diffusion_proj/diffusion-twigs-reproduction/data/QM9"
venv="/scratch/$USER/twigs-venv"              # reused by later runs on the same node
py="$venv/bin/python"
src="$HOME/qm9-twigs-runs/52c9f810-6b49-4a0d-81ba-95313eb312ee"
out="/scratch/$USER/cache-out-${ORX_RUN_ID:-manual}"
keep="$HOME/qm9-twigs-runs/cache-${ORX_RUN_ID:-manual}"
mkdir -p "$out" "$keep"

SCREEN_SAMPLES=${SCREEN_SAMPLES:-256}
CONFIRM_SAMPLES=${CONFIRM_SAMPLES:-1024}

report '{"phase":"setup","step":0,"of":3,"unit":"steps"}'
test -s "$src/last.pt"; test -s "$freeze"; test -s "$data/processed/data_qm9.pt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mapfile -t GPUS < <(tr ',' '\n' <<<"${CUDA_VISIBLE_DEVICES:-0}" | grep -v '^$')
NG=${#GPUS[@]}
echo "host=$(hostname) gpus=$NG (${GPUS[*]}) out=$out"
df -h /scratch | tail -1
report '{"step":1}'          # guards and GPU inventory done
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="/scratch/$USER/uv-cache"
if [[ ! -f "$venv/.ok" ]]; then
  echo "building the reference environment on node scratch (first run on this node)"
  rm -rf "$venv"
  uv venv -q --python 3.10 "$venv"
  uv pip install -q --python "$py" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu124 -r "$freeze"
  touch "$venv/.ok"
fi
NG="$NG" "$py" - <<'PYCHK'
import os, sys
import torch, torch_geometric, rdkit, fcd_torch          # noqa: F401  (import check)
visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f'env ok: torch {torch.__version__} cuda_devices={visible}', flush=True)
if visible == 0:
    sys.exit('CUDA is unavailable on this node (a dead GPU makes CUDA init fail); '
             'refusing to run a GPU timing experiment here')
expected = int(os.environ['NG'])
if visible != expected:
    sys.exit(f'allocated {expected} GPUs but torch sees {visible}; refusing to run')
PYCHK
report '{"step":2}'          # environment ready
# The checkpoint directory is read-only for this job: copy what qm9-sample needs.
work="/scratch/$USER/cache-${ORX_RUN_ID:-manual}"; mkdir -p "$work"
cp "$src/last.pt" "$src/config.json" "$work/"
report '{"step":3}'          # checkpoint staged

# --- phase 1: the cache arithmetic -------------------------------------------------
report '{"phase":"tests","step":0,"of":1,"unit":"suite"}'
# Run the cache tests directly rather than via pytest: pytest's collection needs the package on
# sys.path and its failure output is indistinguishable from a real test failure.
( cd Diffusion_twigs && "$py" - <<'PYTEST'
import sys, traceback
sys.path.insert(0, '.')
import tests.test_caching as t
failed = 0
for name in sorted(n for n in dir(t) if n.startswith('test_')):
    try:
        getattr(t, name)(); print('PASS', name)
    except Exception:
        failed += 1; print('FAIL', name); traceback.print_exc()
print(f'cache tests: {failed} failed')
raise SystemExit(1 if failed else 0)
PYTEST
)
report '{"step":1}'

# One sampling run. $1=tag $2=gpu $3=samples $4..=extra flags
sample_one() {
  local tag=$1 gpu=$2 n=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu "$py" Diffusion_twigs/reproduce.py qm9-sample \
    --workdir "$work" --data-root "$data" --device cuda --samples "$n" --batch-size 16 \
    --sampling-steps 1000 --seed 11 --evaluate-properties --output-dir "$out/$tag" "$@" \
    > "$out/$tag.log" 2>&1
}

# Dispatch a list of "tag:flags" jobs across the available GPUs, NG at a time.
run_jobs() {
  local n=$1; shift
  local -a pending=("$@") pids=() tags=()
  local i=0
  while (( i < ${#pending[@]} )); do
    pids=(); tags=()
    for (( g=0; g<NG && i<${#pending[@]}; g++, i++ )); do
      # Assign one per statement: in a single `local a=.. b=$a`, bash declares both names before
      # assigning, so $a is still unset when b is expanded and `set -u` aborts the run.
      local entry tag flags
      entry=${pending[$i]}
      tag=${entry%%:*}
      flags=${entry#*:}
      echo "  [gpu ${GPUS[$g]}] $tag $flags"
      sample_one "$tag" "${GPUS[$g]}" "$n" $flags & pids+=($!); tags+=("$tag")
    done
    local k=0
    for p in "${pids[@]}"; do
      if ! wait "$p"; then echo "FAILED: ${tags[$k]}"; tail -20 "$out/${tags[$k]}.log"; exit 1; fi
      k=$((k+1))
    done
  done
}

# --- phase 2: caching off must reproduce the uncached path exactly -----------------
report '{"phase":"exactness","step":0,"of":3,"unit":"runs"}'
# Three runs: two identical uncached ones to measure the run-to-run floor (PyG scatter reductions
# are nondeterministic on CUDA), and one with the cache enabled at interval 1, where the cache never
# extrapolates and must therefore be numerically neutral. Few steps: 1000 reverse steps amplify any
# 1e-7 difference chaotically, which would make the comparison meaningless.
EXACT_STEPS=${EXACT_STEPS:-50}
run_jobs 32 "exact_off:--sampling-steps $EXACT_STEPS" \
            "exact_off2:--sampling-steps $EXACT_STEPS" \
            "exact_interval1:--sampling-steps $EXACT_STEPS --cache-interval 1"
report '{"step":3}'
"$py" - "$out/exact_off/samples.pt" "$out/exact_off2/samples.pt" "$out/exact_interval1/samples.pt" <<'PYEXACT'
import sys, torch

def tensors(obj, acc):
    """Collect every tensor reachable from a saved sample record, in a stable order."""
    if torch.is_tensor(obj):
        acc.append(obj)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            tensors(obj[k], acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            tensors(v, acc)
    elif hasattr(obj, '__dict__'):
        for k in sorted(vars(obj), key=str):
            tensors(vars(obj)[k], acc)
    return acc

def worst(a, b):
    ta, tb = tensors(a['molecules'], []), tensors(b['molecules'], [])
    if len(ta) != len(tb) or not ta:
        raise SystemExit(f'sample structures differ: {len(ta)} vs {len(tb)} tensors')
    d = max((x.float() - y.float()).abs().max().item() for x, y in zip(ta, tb))
    return max(d, (a['targets'].float() - b['targets'].float()).abs().max().item()), len(ta)

off, off2, cached = (torch.load(p, weights_only=False) for p in sys.argv[1:4])
floor, n = worst(off, off2)          # two identical uncached runs: pure run-to-run nondeterminism
delta, _ = worst(off, cached)        # uncached vs cache-at-interval-1: should be no worse
print(f'EXACTNESS over {n} tensors: nondeterminism floor (off vs off) = {floor:.3e}; '
      f'cache at interval 1 (off vs cached) = {delta:.3e}', flush=True)
print('::orx:: ' + __import__('json').dumps({'row': 'exactness', 'm': {
    'config': 'interval-1 vs uncached', 'nondeterminism_floor': floor, 'cache_delta': delta}}))
if delta > 5 * floor + 1e-6:
    raise SystemExit('cache at interval 1 perturbs sampling beyond run-to-run noise; '
                     'the hook is not neutral')
print('cache hook is neutral within run-to-run nondeterminism', flush=True)
PYEXACT

# --- phase 3: which extrapolation scheme to trust ---------------------------------
report '{"phase":"calibrate","step":0,"of":4,"unit":"configs"}'
run_jobs 64 \
  "cal_newton_o1:--cache-interval 4 --cache-order 1 --cache-scheme newton" \
  "cal_newton_o2:--cache-interval 4 --cache-order 2 --cache-scheme newton" \
  "cal_taylor_o2p:--cache-interval 4 --cache-order 2 --cache-scheme taylor --cache-sign 1" \
  "cal_taylor_o2m:--cache-interval 4 --cache-order 2 --cache-scheme taylor --cache-sign -1"
report '{"step":4}'

# --- phase 4: speed/quality sweep --------------------------------------------------
screen=("screen_baseline:")
for D in 2 3 4 5 8; do
  for M in 0 1 2; do
    screen+=("screen_D${D}_o${M}:--cache-interval $D --cache-order $M --cache-scheme newton")
  done
done
report "{\"phase\":\"screen\",\"step\":0,\"of\":${#screen[@]},\"unit\":\"configs\"}"
run_jobs "$SCREEN_SAMPLES" "${screen[@]}"
report "{\"step\":${#screen[@]}}"
"$py" Diffusion_twigs/repro/cache_report.py "$out" screen

# --- phase 5: confirm the best configs at a larger sample count -------------------
mapfile -t best < <("$py" Diffusion_twigs/repro/cache_report.py "$out" pick)
confirm=("confirm_baseline:")
for entry in "${best[@]}"; do confirm+=("confirm_${entry}"); done
report "{\"phase\":\"confirm\",\"step\":0,\"of\":${#confirm[@]},\"unit\":\"configs\"}"
run_jobs "$CONFIRM_SAMPLES" "${confirm[@]}"
report "{\"step\":${#confirm[@]}}"
"$py" Diffusion_twigs/repro/cache_report.py "$out" confirm

# Keep the small artefacts on shared storage; the samples stay on node scratch (home is near quota).
cp "$out"/*/sample_metrics.json "$keep"/ 2>/dev/null || true
for d in "$out"/*/; do
  tag=$(basename "$d")
  [[ -s "$d/sample_metrics.json" ]] && cp "$d/sample_metrics.json" "$keep/$tag.json"
done
cp "$out"/*.log "$keep"/ 2>/dev/null || true
echo "Scratch results in $out; metrics kept in $keep"
