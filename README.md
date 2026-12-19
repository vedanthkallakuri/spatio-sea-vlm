# Spatio-Sea-VLM: Spatial Reasoning and Understanding Underwater for VLMs

VLMs struggle at spatial reasoning and 3D spatial understanding. Underwater, this failure mode is further revealaed due to blur, caustics, light attenuation, etc. We built a set of underwater spatial understanding question answer pairs and use it to train a VLM (Qwen2.5-VL, 3B parameters) through various methods. After training, we show answers are far more accurate compared to baselines.

**Dataset** We use FLSea, a public dataset of underwater video taken in the Red Sea and the Mediterranean, which comes with depth maps giving the ground truth distance to most points in each frame. For each frame, we apply Grounding-Dino for object detection, then use SAM2 to generate segmentaiton masks for objects of interest such as pillars, large stones, coral, etc. Combining these detections with the depth map gives each object's true position in 3D, allowing us to ask questions like *"How far is the coral from the camera?"*, *"How far apart are these two rocks?"* or *"Is A behind B?"* and know the correct answer. The test set has 659 question answer pairs

**How we trained.** We trained the VLM through two methods. The first was through supervised finetuning using LoRA. The second was RL finetuning using GRPO. We also tried GRPO finetuning after supervised fine tuning.

## Results

For the distance questions, the table shows the average error as a percentage of the true distance (lower is better).
For the behind/front questions, it shows the percentage answered correctly (higher is better, and 50% is a coin flip). Nautilus, SpaceQwen, and Qwen2.5-VL-3B were taken as baselines.

| Model | Distance to camera | Distance between objects | Vertical gap | Horizontal gap | Object width | Behind? | In front? |
|---|---|---|---|---|---|---|---|
| Always guessing the typical answer | 44% | 59% | 37% | 44% | 29% | 50% | 50% |
| Qwen2.5-VL-3B (before training) | 817% | 1736% | 994% | 1043% | 383% | 48% | 51% |
| SpaceQwen2.5-VL-3B | 293% | 459% | 414% | 403% | 320% | 53% | 61% |
| NAUTILUS (7B, underwater model) | 300% | 800% | 1119% | 480% | 135% | 51% | 51% |
| Ours: SFT | **33%** | **36%** | **37%** | 41% | **24%** | 81% | 87% |
| Ours: GRPO | 53% | 119% | 46% | 132% | 27% | 76% | 81% |
| Ours: SFT, then GRPO | 37% | 41% | 41% | **36%** | 25% | **83%** | **88%** |

Before training, the models are often off by several times the true distance and do no better than chance on
behind/front. After training, typical errors drop to around a third of the true distance and behind/front
accuracy rises to over 80%.

## Examples

<img src="results/spatial_test_seed0/marked/0300_horizontal_distance.jpg" width="480">

*How far apart are the two rocks, horizontally?* True answer: **1.06 m**

Before training: 100 m · SpaceQwen: 1.5 m · NAUTILUS: 10 m · **Ours (SFT): 1.02 m** · Ours (SFT, then GRPO): 0.93 m

<img src="results/spatial_test_seed0/marked/0010_camera_distance.jpg" width="480">

*How far is the coral in box A from the camera?* True answer: **2.99 m**

Before training: 10 m · SpaceQwen: 10 m · NAUTILUS: "Far away" · **Ours (SFT): 2.6 m** · Ours (SFT, then GRPO): 2.8 m

## Running it

```
scripts/dataset/     make_splits.py, flsea_object_eval.py (Grounding DINO + SAM2), spatial_qa.py (question generation + eval)
scripts/training/    sft_train.py, grpo_train.py
scripts/evaluation/  flsea_eval.py (model loading / prompting / scoring), nautilus_spatial_eval.py
splits/              train/val/test frame lists
results/             summaries for the test set
```

You need an NVIDIA GPU, Docker and a copy of the FLSea-VI dataset. Set the dataset location at the top of
`scripts/dataset/spatial_qa.py` and in `run_docker.sh`. Then, from the repo root:

```sh
./run_docker.sh python scripts/dataset/spatial_qa.py --split train --questions-only   # make the training questions
./run_docker.sh python scripts/dataset/spatial_qa.py --split test --questions-only    # make the test questions
./run_docker.sh python scripts/training/sft_train.py --questions results/spatial_train_seed0/questions.jsonl   # train
./run_docker.sh python scripts/dataset/spatial_qa.py --questions results/spatial_test_seed0/questions.jsonl \
    --adapter checkpoints/sft_qwen/final --out results/spatial_test_seed0_sft   # test
```
