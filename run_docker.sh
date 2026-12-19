#!/usr/bin/env bash
# Run a command in the spatiosea-rl container on one GPU, with the repo, HF cache and datasets mounted.
#   GPU=0 ./run_docker.sh python -u grpo_train.py ...
set -euo pipefail
cd "$(dirname "$0")"
exec docker run --rm --gpus "device=${GPU:-0}" --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e HF_HOME=/hf-cache -e HF_HUB_OFFLINE=1 \
  -v "$PWD:/app" -v "$PWD/.cache/huggingface:/hf-cache" -v /mnt/workspace/datasets:/mnt/workspace/datasets:ro \
  -w /app "${IMAGE:-spatiosea-rl}" "$@"
