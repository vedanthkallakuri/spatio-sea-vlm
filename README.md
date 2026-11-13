# SpaceQwen FLSea evaluation on golduck

The FLSea evaluator supports `--model spaceqwen` and `--model qwen` (the default). Both models use the same marked images, question prompts, greedy decoding, answer parsing, and scoring. Use the saved raw Qwen run as the question source to reproduce its exact 50 binary and 50 metric examples. That run sampled across scenes. Its scores are a pilot comparison.

## Build on golduck

From your local shell, SSH to golduck and enter the updated checkout there. Run the remaining commands on golduck. The host needs Docker with NVIDIA GPU support. The image installs Python dependencies, PyTorch, and its CUDA runtime inside the container.

```sh
ssh golduck
cd /path/to/underwater_vlm
docker build -t underwater-vlm .
docker run --rm --gpus 1 --entrypoint python underwater-vlm \
  -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported(), "GPU must support bfloat16"'
```

Set `FLSEA_ARCHIVE` to the host directory containing `canyons/` and `red_sea/`. Use the GPU assigned to you. The first run downloads the checkpoint from Hugging Face into a cache shared by later containers.

```sh
FLSEA_ARCHIVE=/mnt/workspace/datasets/FLSea/FLSea_VI/archive
HF_CACHE="$PWD/.cache/huggingface"
mkdir -p "$HF_CACHE" "$PWD/results"

run_eval() {
  docker run --rm --gpus 1 --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$FLSEA_ARCHIVE,target=/data/flsea,readonly" \
    --mount "type=bind,source=$PWD/results,target=/results" \
    --mount "type=bind,source=$HF_CACHE,target=/hf-cache" \
    -e HF_HOME=/hf-cache underwater-vlm \
    --dataset-root /data/flsea "$@"
}

# One question of each type to verify inference and output.
run_eval --model spaceqwen \
  --questions-from /results/flsea_raw_seed0/results.jsonl \
  --n-binary 1 --n-metric 1 --out /results/flsea_spaceqwen_smoke

# All 100 questions from the saved run.
run_eval --model spaceqwen \
  --questions-from /results/flsea_raw_seed0/results.jsonl \
  --out /results/flsea_spaceqwen_raw_seed0
```

`--gpus 1` exposes one GPU. If you need to select a specific GPU, replace it with `--gpus device=GPU_INDEX`, using the index shown by `nvidia-smi`. If golduck has an existing NVIDIA Docker workflow, use its GPU selection and bind-mount conventions.

Open `results/flsea_spaceqwen_raw_seed0/summary.txt` for scores, `results.jsonl` for prompts, responses, predictions, and ground truth, and `marked/` for the input images. Compare with `results/flsea_raw_seed0/summary.txt`. If you want to rerun stock Qwen in the same container, use `--model qwen` and a new `--out` directory.

Replay reads RGB files and uses the saved depth labels for scoring. To sample new questions, omit `--questions-from` and use `--seed`, `--n-binary`, and `--n-metric` as needed. Sampling requires the corresponding depth maps on disk. The full run can run in a `tmux` session on golduck if one is available.
