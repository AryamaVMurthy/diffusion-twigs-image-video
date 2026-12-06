#!/usr/bin/env bash
# SPROUT-R video pilot on Modal: twig-scored seed search + consensus mask, YouTube-VOS text edits (113 pairs).
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo '::orx:: {"phase":"setup"}'
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 HF_HOME=/tmp/hf TOKENIZERS_PARALLELISM=false
mkdir -p /tmp/bin && cat > /tmp/bin/wget <<'SH'
#!/usr/bin/env python3
# minimal wget stand-in: wget [-q] [-c] -O out url
import sys, shutil, urllib.request
a = sys.argv[1:]; out = a[a.index("-O") + 1]; url = a[-1]
with urllib.request.urlopen(url) as r, open(out, "wb") as f: shutil.copyfileobj(r, f, 1 << 22)
SH
chmod +x /tmp/bin/wget; export PATH="/tmp/bin:$PATH"
cat > /tmp/bin/unzip <<'SH'
#!/usr/bin/env python3
# minimal unzip stand-in: unzip [-q] [-o] zip [patterns...] [-d dir]
import sys, zipfile, fnmatch
a = [x for x in sys.argv[1:] if x not in ("-q", "-o")]
d = "."
if "-d" in a: i = a.index("-d"); d = a[i + 1]; del a[i:i + 2]
z, pats = zipfile.ZipFile(a[0]), a[1:]
names = [n for n in z.namelist() if not pats or any(fnmatch.fnmatch(n, p) for p in pats)]
z.extractall(d, names)
SH
chmod +x /tmp/bin/unzip
export PATH="/tmp/bin:$PATH"
grep -vE '^(#|torch([= ]|$)|torchvision|pytest|matplotlib)' requirements.txt | grep -v '^\s*$' | sed -E '/^(diffusers|transformers|peft|accelerate|safetensors|huggingface-hub)==/!s/==.*//' > /tmp/req.txt   # image is Python 3.11: unpin the rest
uv pip install --system -q -r /tmp/req.txt "brotli>=1.2" "zstandard>=0.23" "jinja2>=3.1.6" qwen-vl-utils   # httpx2 decoders need the newer APIs
echo '::orx:: {"phase":"data"}'
mkdir -p DATA/coco RUNS
python - <<'PY'
import urllib.request, zipfile, io
u = "https://drive.usercontent.google.com/download?id=13ej3YIkvPzqs06fHv4Ln-31uItbckCGl&export=download&confirm=t"
zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u).read())).extractall("DATA")
PY
(cd DATA && sha256sum -c --quiet SHA256SUMS) && echo "video eval data verified"
cp scripts/modal/video_assets/splits.json DATA/coco/splits.json
python scripts/checkpoints.py fetch RUNS
ls RUNS/wan/W1 RUNS/wan/VT_twig
python - <<'PY'
import json
base = {"kind": "wan", "lora_rank": 32, "ckpt": "RUNS/wan/W1/ckpt_3000.pt", "src_cfg": 1.5}
vt = dict(base, twig="RUNS/wan/VT_twig/twig_1000.pt", twig_steps=[1], twig_restart=True, twig_early_exit=True,
          twig_mode="pred", twig_extrap=0.5)
arms = {"vt05": vt,   # W1 vs vt05 is already in the paper; saves Modal time
        "vt05_cons4": dict(vt, twig_seeds=4, twig_pick="first", twig_consensus=True),
        "vt05_pick4": dict(vt, twig_seeds=4, twig_pick="score"),
        "vt05_rand4": dict(vt, twig_seeds=4, twig_pick="random"),
        "vt05_pickcons4": dict(vt, twig_seeds=4, twig_pick="score", twig_consensus=True)}
json.dump(arms, open("/tmp/arms.json", "w"))
PY
echo '::orx:: {"phase":"evaluate"}'
python -m twigs.cli --data DATA --runs RUNS edit_eval --name pilot --test test --no-baselines --subsets '[8]' --ckpts "$(cat /tmp/arms.json)"
python - <<'PY'
import pandas as pd, json
df = pd.read_csv("RUNS/edit_eval/pilot/edit_scores.csv")
cols = [c for c in ("mask_iou", "psnr", "identity", "vlm_change_done", "lpips", "bg_psnr") if c in df.columns]
print(df.groupby("variant")[cols].mean().round(4).to_string())
base = df[df.variant == "W1"].set_index("key") if "key" in df.columns else None
for v, g in df.groupby("variant"):
    print("::orx:: " + json.dumps({"row": "arms", "m": {"arm": v, **{c: float(g[c].mean()) for c in cols}}}))
print("CSV_BEGIN"); print(df.to_csv(index=False)); print("CSV_END")
PY
python - <<'PY' || true
from huggingface_hub import HfApi
a = HfApi(); repo = f"{a.whoami()['name']}/twigs-pixeldit-tb"
a.upload_file(path_or_fileobj="RUNS/edit_eval/pilot/edit_scores.csv", path_in_repo="video_pilot/edit_scores.csv", repo_id=repo)
print("uploaded scores to", repo)
PY
