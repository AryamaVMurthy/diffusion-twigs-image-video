#!/bin/bash
# Slurm account: export SBATCH_ACCOUNT=<your-account> before sbatch (sbatch reads it from the environment).
#SBATCH -p u22
#SBATCH -w node08
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=twigs-setup
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
ROOT=/scratch/$USER/twigs
mkdir -p $ROOT/hf $ROOT/runs $ROOT/data
export PATH="$HOME/.local/bin:$PATH" UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_BUILDS=2 UV_CONCURRENT_INSTALLS=2 UV_LINK_MODE=copy
export UV_CACHE_DIR=$ROOT/uv-cache UV_PYTHON_INSTALL_DIR=$ROOT/uv-python
echo "host=$(hostname) start=$(date --iso-8601=seconds)"
cd $ROOT
[ -d venv ] || uv venv venv --python 3.12
. venv/bin/activate
uv pip install "torch==2.14.1" torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install diffusers==0.43.0 transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 safetensors==0.8.0 scipy==1.18.1 \
  numpy==2.5.4 pandas==3.1.1 pillow==13.0.0 pyyaml==6.0.4 sentencepiece==0.2.3 huggingface-hub==2.4.0 torch-fidelity \
  matplotlib pytest protobuf lpips==0.1.4 torchmetrics
python -c "import torch, diffusers, transformers; print(torch.__version__, torch.version.cuda, diffusers.__version__, transformers.__version__)"
export HF_HOME=$ROOT/hf
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Efficient-Large-Model/Sana_600M_512px_diffusers", allow_patterns=["*.json", "tokenizer/*", "*/diffusion_pytorch_model.safetensors", "text_encoder/model-0000*-of-00002.safetensors", "text_encoder/*.json"])
for r in ("facebook/mask2former-swin-large-coco-panoptic", "apple/DepthPro-hf", "openai/clip-vit-large-patch14", "depth-anything/Depth-Anything-V2-Small-hf",
          "facebook/dinov2-base", "usyd-community/vitpose-base-simple", "Qwen/Qwen2.5-VL-7B-Instruct"):
    snapshot_download(r, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
snapshot_download("facebook/detr-resnet-50", revision="no_timm", allow_patterns=["*.json", "*.safetensors", "*.bin"])
print("models ok")
PY
du -sh $ROOT/hf $ROOT/venv
echo "end=$(date --iso-8601=seconds)"
