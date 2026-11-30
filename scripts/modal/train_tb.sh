#!/usr/bin/env bash
# Sana T-B recipe on PixelDiT, one H100 on Modal. Config (steps, tag) comes from scripts/modal/tb.conf.
set -euo pipefail
steps=6000 batch=32 micro=16 tag=full
[[ -f scripts/modal/tb.conf ]] && source scripts/modal/tb.conf
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo '::orx:: {"phase":"setup"}'
export PIXELDIT_SOURCE=/tmp/PixelDiT HF_HOME=/tmp/hf PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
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
python - <<'PY'
import io, os, tarfile, urllib.request
u = "https://codeload.github.com/NVlabs/PixelDiT/tar.gz/f7d7c35f71893d81c6e71d2576ea80601a1e8529"
tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(u).read())).extractall("/tmp/pdx")
os.rename("/tmp/pdx/" + os.listdir("/tmp/pdx")[0], os.environ["PIXELDIT_SOURCE"])
PY
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
uv pip install --system -q diffusers==0.43.0 transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 safetensors==0.8.0 \
    scipy pandas pillow pyyaml sentencepiece==0.2.3 huggingface-hub==2.4.0 protobuf "$PIXELDIT_SOURCE"
python -m scripts.modal.train_tb --steps "$steps" --batch "$batch" --micro "$micro" --tag "$tag"
