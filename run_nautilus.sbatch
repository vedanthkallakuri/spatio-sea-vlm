#!/bin/bash
#SBATCH --job-name=nautilus_eval
#SBATCH --account=rob498_rob598s002f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/mraditya/underwater_vlm/logs/nautilus_%j.log

# Usage: sbatch run_nautilus.sbatch [extra args, e.g. --limit 3 --out results/nautilus_smoke]
# No cuda module: the pip torch wheel bundles its own CUDA 12.4 libs, and a system
# CUDA on LD_LIBRARY_PATH breaks it (undefined symbol __nvJitLinkComplete_12_4).
module purge
module load python/3.10.4
source ~/venvs/nautilus/bin/activate
python -c "import torch; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available())" || exit 1
cd ~/underwater_vlm
nvidia-smi --query-gpu=name,memory.total --format=csv
# Weights must already be downloaded (4 safetensors shards)
[ "$(ls ~/models/Nautilus-qwen-instruct-7b/model-0000?-of-00004.safetensors 2>/dev/null | wc -l)" = 4 ] \
    || { echo "weights missing in ~/models/Nautilus-qwen-instruct-7b"; exit 1; }
python nautilus_spatial_eval.py --nautilus-repo ~/NAUTILUS \
    --checkpoint ~/models/Nautilus-qwen-instruct-7b "$@"
