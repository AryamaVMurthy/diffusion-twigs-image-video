#!/bin/bash
# Sync code to Turing without touching remote logs/outputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
git rev-parse HEAD > GIT_SHA
rsync -az --delete --exclude '.venv' --exclude '__pycache__' --exclude 'results' --exclude '.pytest_cache' \
  --exclude 'docs/inspection' --exclude '.git' --exclude 'logs' ./ turing:~/twigs/
