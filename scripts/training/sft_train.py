"""SFT baseline: supervised fine-tuning of Qwen2.5-VL (LoRA) on the same spatial questions as grpo_train.py.

Target for each question (same format the eval parses):
    <think>{gt_text}</think>
    <answer>{value}</answer>          value = meters with 2 decimals, or yes/no
Loss only on the answer tokens. Same LoRA config as GRPO (grpo_train.add_lora), so the two are comparable.

    python scripts/training/sft_train.py --questions results/spatial_train_seed0/questions.jsonl --out checkpoints/sft_qwen
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets scripts/<folder>/ modules import each other
from dataset import spatial_qa as sq
from evaluation import flsea_eval as fe
from training import grpo_train as gt


def target(q):
    value = f"{q['answer']:.2f}" if q["kind"] in sq.NUMERIC else q["answer"]
    return f"<think>{q['gt_text']}</think>\n<answer>{value}</answer>"


def encode(processor, q, image, device):
    """input_ids etc. for prompt + target, with labels = -100 on the prompt."""
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q["prompt"]}]}]
    prompt = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full = prompt + target(q) + "<|im_end|>\n"
    inputs = processor(text=[full], images=[image], return_tensors="pt").to(device)
    n_prompt = processor(text=[prompt], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = inputs["input_ids"].clone()
    labels[:, :n_prompt] = -100
    inputs["labels"] = labels
    return inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--model", default="qwen", choices=fe.MODELS)
    ap.add_argument("--out", default="checkpoints/sft_qwen")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    qfile = Path(args.questions)
    questions = [json.loads(l) for l in open(qfile)]
    marked = qfile.parent / "marked"
    rng = random.Random(args.seed)
    if args.limit:
        questions = rng.sample(questions, args.limit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, processor = fe.load_model(fe.MODELS[args.model])
    model = gt.add_lora(model)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    total = args.epochs * len(questions) // args.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / total))

    log = open(out / "train_log.jsonl", "w")
    step, n, losses, t0 = 0, 0, [], time.time()
    for epoch in range(args.epochs):
        rng.shuffle(questions)
        for q in questions:
            image = Image.open(marked / f"{q['id']:04d}_{q['kind']}.jpg").convert("RGB")
            loss = model(**encode(processor, q, image, model.device), use_cache=False).loss
            (loss / args.accum).backward()
            losses.append(loss.item())
            n += 1
            log.write(json.dumps({"q": n, "epoch": epoch, "kind": q["kind"], "loss": loss.item()}) + "\n")
            if n % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 25 == 0:
                    log.flush()
                    print(f"[{(time.time() - t0) / 60:6.1f} min] epoch {epoch} step {step:4d}/{total}  "
                          f"loss (last 200) {np.mean(losses[-200:]):.4f}", flush=True)
        model.save_pretrained(out / f"epoch_{epoch + 1}")
        print(f"saved adapter to {out / f'epoch_{epoch + 1}'}", flush=True)
    model.save_pretrained(out / "final")
    processor.save_pretrained(out / "final")


if __name__ == "__main__":
    main()
