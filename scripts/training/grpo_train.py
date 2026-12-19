"""Minimal GRPO (RL) fine-tuning of Qwen2.5-VL on the spatial QA questions, rewarded with "points".

For each question:
  1. sample G answers from the current model
  2. score each answer with points (see reward())
  3. advantage = (points - mean of the group) / std of the group   -> better-than-siblings answers go up
  4. loss = -advantage * log p(answer)                             -> plain policy gradient

Simplifications (on purpose, this is boilerplate):
  - one gradient step per batch of samples -> no PPO ratio/clipping needed (it would be exactly 1)
  - no KL penalty / reference model (as in Dr.GRPO / DAPO)
  - LoRA, so the 3B model fits on one GPU
  - one question at a time, gradients accumulated over --accum questions

Build training questions first (same pipeline as the test set, train scenes):
    python scripts/dataset/spatial_qa.py --split train --questions-only --out results/spatial_train_seed0
Then:
    python scripts/training/grpo_train.py --questions results/spatial_train_seed0/questions.jsonl
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets scripts/<folder>/ modules import each other
from dataset import spatial_qa as sq
from evaluation import flsea_eval as fe


# ---------------------------------------------------------------- reward ("points")

def reward(response, q):
    """Points for one sampled response to question q."""
    ans = fe.extract_tag(response, "answer")
    if ans is None:
        return 0.0                                   # ignored the format: no points
    points = 0.1                                     # small bonus for using <answer> tags
    if q["kind"] in sq.YESNO:
        points += 1.0 if sq.parse_yesno(ans) == q["answer"] else 0.0
    else:
        pred, gt = fe.parse_meters(ans), q["answer"]
        if pred and pred > 0:
            ratio = max(pred / gt, gt / pred)
            points += 1.0 if ratio < 1.25 else 0.5 if ratio < 2 else 0.0
    return points


# ---------------------------------------------------------------- one GRPO step

def grpo_step(model, processor, prompt, image, reward_fn, G, max_new_tokens):
    """Sample G answers, score each with reward_fn(text) -> float.
    Returns (loss, rewards, texts); loss is None if all answers scored the same."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    P = inputs["input_ids"].shape[1]

    # 1. sample G answers (no grad)
    model.eval()
    with torch.no_grad():
        seqs = model.generate(**inputs, do_sample=True, temperature=1.0, top_p=1.0,
                              max_new_tokens=max_new_tokens, num_return_sequences=G)
    completions = seqs[:, P:]
    texts = processor.batch_decode(completions, skip_special_tokens=True)

    # 2. points -> 3. group-normalized advantages
    rewards = torch.tensor([reward_fn(t) for t in texts], device=model.device)
    if rewards.std() < 1e-6:
        return None, rewards, texts                   # every sample equally good/bad: no learning signal
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    # mask: completion tokens up to and including the first end-of-turn token
    eos = torch.tensor([processor.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                        processor.tokenizer.pad_token_id], device=model.device)
    is_eos = torch.isin(completions, eos)
    first_eos = torch.where(is_eos.any(1), is_eos.int().argmax(1), completions.shape[1] - 1)
    mask = (torch.arange(completions.shape[1], device=model.device)[None] <= first_eos[:, None]).float()

    # 4. log-probs of the sampled tokens under the current model (with grad)
    model.train()
    out = model(input_ids=seqs,
                attention_mask=torch.cat([inputs["attention_mask"].repeat(G, 1), mask.long()], 1),
                pixel_values=inputs["pixel_values"].repeat(G, 1),
                image_grid_thw=inputs["image_grid_thw"].repeat(G, 1),
                use_cache=False)
    logits = out.logits[:, P - 1:-1].float()          # logits at position t predict token t+1
    logp = torch.log_softmax(logits, -1).gather(-1, completions[..., None])[..., 0]

    loss = -(adv[:, None] * logp * mask).sum() / mask.sum()
    return loss, rewards, texts


def add_lora(model, r=16, init_adapter=None):
    """Wrap the model with LoRA adapters on the language model's attention (vision tower stays frozen).
    init_adapter: continue training an existing adapter (e.g. the SFT one) instead of starting from zero."""
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, help="questions.jsonl from spatial_qa.py (marked/ next to it)")
    ap.add_argument("--model", default="qwen", choices=fe.MODELS)
    ap.add_argument("--out", default="checkpoints/grpo_qwen")
    ap.add_argument("--G", type=int, default=8, help="samples per question (the 'group')")
    ap.add_argument("--accum", type=int, default=4, help="questions per optimizer step")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=None, help="stop after this much wall-clock time")
    ap.add_argument("--save-every", type=int, default=50, help="save the adapter every N optimizer steps")
    ap.add_argument("--limit", type=int, default=None, help="only use this many questions (smoke tests)")
    ap.add_argument("--init-adapter", default=None, help="start from this LoRA adapter (e.g. SFT) instead of zero")
    args = ap.parse_args()

    qfile = Path(args.questions)
    questions = [json.loads(l) for l in open(qfile)]
    marked = qfile.parent / "marked"
    rng = random.Random(args.seed)
    if args.limit:
        questions = rng.sample(questions, args.limit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.minutes * 60 if args.minutes else float("inf")

    model, processor = fe.load_model(fe.MODELS[args.model])
    model = add_lora(model, init_adapter=args.init_adapter)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    def save(tag):
        model.save_pretrained(out / tag)            # LoRA adapter only
        print(f"saved adapter to {out / tag}", flush=True)

    step, n, history, t0 = 0, 0, [], time.time()
    log = open(out / "train_log.jsonl", "w")
    for epoch in range(args.epochs):
        rng.shuffle(questions)
        for q in questions:
            if time.time() > deadline:
                break
            image = Image.open(marked / f"{q['id']:04d}_{q['kind']}.jpg").convert("RGB")
            loss, rewards, texts = grpo_step(model, processor, q["prompt"], image, lambda t: reward(t, q),
                                             args.G, args.max_new_tokens)
            history.append(rewards.mean().item())
            n += 1
            log.write(json.dumps({"q": n, "id": q["id"], "kind": q["kind"], "rewards": rewards.tolist(),
                                  "loss": None if loss is None else loss.item(),
                                  "len": float(np.mean([len(t) for t in texts]))}) + "\n")
            log.flush()
            if loss is not None:
                (loss / args.accum).backward()
            if n % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 5 == 0:
                    print(f"[{(time.time() - t0) / 60:6.1f} min] epoch {epoch} step {step:4d} (q {n})  "
                          f"mean points last 100 q: {np.mean(history[-100:]):.3f}", flush=True)
                if step % args.save_every == 0:
                    save(f"step_{step:05d}")
    save("final")
    processor.save_pretrained(out / "final")


if __name__ == "__main__":
    main()
