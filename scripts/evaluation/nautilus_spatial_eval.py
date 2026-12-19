"""Run NAUTILUS (Qwen2.5-VL-7B variant) on the GroundingDINO spatial questions.

Uses questions.jsonl from an existing spatial results folder and reuses that folder's marked/ images
(boxes already drawn). Only questions whose image + boxes match an existing marked image are run,
since the raw FLSea images are not on this machine.

Output (same format as results/spatial_test_seed0): results.jsonl, summary.txt, marked/

    python scripts/evaluation/nautilus_spatial_eval.py --nautilus-repo ~/NAUTILUS --checkpoint ~/models/Nautilus-qwen-instruct-7b
"""
import argparse
import glob
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

IMAGE_TOKEN_ID = 151655
NUMERIC = ["camera_distance", "distance", "vertical_distance", "horizontal_distance", "width"]
YESNO = ["behind", "front"]


# ---------------------------------------------------------------- data

def box_key(q):
    return q["image"], json.dumps({k: v["box"] for k, v in q["objects"].items()}, sort_keys=True)


def build_jobs(src, questions_file="questions.jsonl"):
    """Questions paired with an existing marked image showing the same image + boxes.
    questions_file='results.jsonl' re-asks exactly the questions the earlier (Qwen) run answered."""
    questions = [json.loads(l) for l in open(src / questions_file)]
    if questions_file == "results.jsonl":  # drop the earlier model's outputs, keep the question record
        questions = [{k: v for k, v in q.items() if k not in ("response", "answer_text", "pred")} for q in questions]
    old = [json.loads(l) for l in open(src / "results.jsonl")]
    by_id = {}  # marked/<id>_<kind>.jpg, any zero-padding (000_ or 0000_)
    for f in glob.glob(str(src / "marked" / "*_*.jpg")):
        head = Path(f).name.split("_")[0]
        if head.isdigit():
            by_id[int(head)] = f
    old_by_id = {o["id"]: o for o in old}
    marked = {}
    for o in old:
        if o["id"] in by_id:
            marked.setdefault(box_key(o), by_id[o["id"]])

    def image_for(q):
        # prefer the exact file the earlier run used for this question id; else any image with same boxes
        o = old_by_id.get(q["id"])
        if o is not None and q["id"] in by_id and box_key(o) == box_key(q):
            return by_id[q["id"]]
        return marked.get(box_key(q))

    jobs = [(q, image_for(q)) for q in questions if image_for(q) is not None]
    return jobs, len(questions)


# ---------------------------------------------------------------- model (follows NAUTILUS scripts/inference.py)

def load_model(repo, checkpoint):
    sys.path.insert(0, str(Path(repo) / "qwen-vl-finetune"))
    from qwenvl.nautilus_model.Qwen2_5_VL_Nautilus_ForConditionalGeneration import \
        Qwen2_5_VL_Nautilus_ForConditionalGeneration
    model = Qwen2_5_VL_Nautilus_ForConditionalGeneration.from_pretrained(
        checkpoint, attn_implementation="sdpa", torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    processor = AutoProcessor.from_pretrained(checkpoint, min_pixels=1 * 28 * 28, max_pixels=1338 * 28 * 28)
    return model, processor


def double_image_tokens(input_ids, attention_mask):
    """NAUTILUS duplicates every image token (its encoder adds a second set of visual features)."""
    ids, mask = [], []
    for t, m in zip(input_ids[0].tolist(), attention_mask[0].tolist()):
        ids.append(t); mask.append(m)
        if t == IMAGE_TOKEN_ID:
            ids.append(t); mask.append(m)
    return torch.tensor([ids], dtype=input_ids.dtype), torch.tensor([mask], dtype=attention_mask.dtype)


def ask(model, processor, image_path, prompt, max_new_tokens):
    from qwen_vl_utils import process_vision_info
    messages = [{"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
    inputs["input_ids"], inputs["attention_mask"] = double_image_tokens(inputs["input_ids"], inputs["attention_mask"])
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0].strip()


# ---------------------------------------------------------------- parsing (same rules as flsea_eval.py)

def extract_tag(s, tag):
    m = re.findall(rf"<{tag}>(.*?)</{tag}>", s, flags=re.S | re.I)
    return m[-1].strip() if m else None


def parse_meters(ans):
    if ans is None:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(cm|centimet|mm|millimet)?", ans.lower())
    if not m:
        return None
    v = float(m.group(1))
    unit = m.group(2) or ""
    return v / 100 if unit.startswith("c") else v / 1000 if unit.startswith("m") else v


def parse_yesno(ans):
    m = re.fullmatch(r"\W*(yes|no)\W*", ans.lower()) if ans is not None else None
    return m.group(1) if m else None


# ---------------------------------------------------------------- summary (same layout as spatial_test_seed0/summary.txt)

def summarize(rows, out, split):
    tags = sum(r["answer_text"] is not None for r in rows)
    L = [f"split={split}  n={len(rows)}  <answer> tag present: {tags}/{len(rows)}", ""]
    L.append(f"{'NUMERIC':20s} {'n':>3s} {'parsed':>6s} {'AbsRel':>7s} {'MedAE':>6s} {'d<1.25':>7s} {'Pearson':>7s} | "
             f"{'const AbsRel':>12s} {'const d<1.25':>12s}")
    for k in NUMERIC:
        rs = [r for r in rows if r["kind"] == k]
        if not rs:
            continue
        ok = [r for r in rs if r["pred"] is not None and r["pred"] > 0]
        all_gt = np.array([r["answer"] for r in rs])
        c = np.median(all_gt)
        c_ratio = np.maximum(c / all_gt, all_gt / c)
        c_abs, c_d = np.mean(np.abs(c - all_gt) / all_gt), np.mean(c_ratio < 1.25)
        if ok:
            g = np.array([r["answer"] for r in ok]); p = np.array([r["pred"] for r in ok])
            ratio = np.maximum(p / g, g / p)
            pear = np.corrcoef(p, g)[0, 1] if len(g) > 1 and p.std() > 0 else float("nan")
            stats = (np.mean(np.abs(p - g) / g), np.median(np.abs(p - g)), np.mean(ratio < 1.25), pear)
        else:
            stats = (float("nan"),) * 4
        L.append(f"{k:20s} {len(rs):3d} {len(ok):6d} {stats[0]:7.2f} {stats[1]:6.2f} {stats[2]:7.1%} {stats[3]:7.2f} | "
                 f"{c_abs:12.2f} {c_d:12.1%}")
    L += ["", f"{'YES/NO':20s} {'n':>3s} {'acc':>6s} {'said yes':>9s} {'GT yes':>7s} {'invalid':>7s}   (chance 50%)"]
    for k in YESNO:
        rs = [r for r in rows if r["kind"] == k]
        if not rs:
            continue
        acc = np.mean([r["pred"] == r["answer"] for r in rs])
        L.append(f"{k:20s} {len(rs):3d} {acc:6.1%} {sum(r['pred'] == 'yes' for r in rs):9d} "
                 f"{sum(r['answer'] == 'yes' for r in rs):7d} {sum(r['pred'] is None for r in rs):7d}")
    L += ["", "AbsRel = mean |pred-gt|/gt;  MedAE = median |pred-gt| (m);  d<1.25 = % within 25% of GT;",
          "const = always answering the median GT of that type (a model should beat this)."]
    text = "\n".join(L)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/spatial_test_seed0")
    ap.add_argument("--out", default="results/spatial_test_nautilus_seed0")
    ap.add_argument("--nautilus-repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="only run the first N questions (smoke test)")
    ap.add_argument("--show-response", action="store_true", help="print each full model response to the log")
    ap.add_argument("--questions", default="questions.jsonl",
                    help="file in --src to read questions from; results.jsonl = same questions as the earlier run")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    (out / "marked").mkdir(parents=True, exist_ok=True)
    jobs, n_total = build_jobs(src, args.questions)
    jobs = jobs[:args.limit] if args.limit else jobs
    print(f"{len(jobs)} of {n_total} questions have a matching marked image in {src}/marked")

    model, processor = load_model(args.nautilus_repo, args.checkpoint)
    rows = []
    with open(out / "results.jsonl", "w") as f:
        for q, img in jobs:
            dst = out / "marked" / Path(img).name  # keep the source naming
            shutil.copy(img, dst)
            r = dict(q)
            r["response"] = ask(model, processor, str(dst), q["prompt"], args.max_new_tokens)
            r["answer_text"] = extract_tag(r["response"], "answer")
            # NAUTILUS usually ignores the <answer> format and replies tersely ("10", "yes"); fall back to the
            # raw response for pred. answer_text stays None so format compliance is still visible.
            r["pred"] = (parse_yesno if q["kind"] in YESNO else parse_meters)(
                r["answer_text"] if r["answer_text"] is not None else r["response"])
            f.write(json.dumps(r) + "\n"); f.flush()
            rows.append(r)
            gt = q["answer"] if q["kind"] in YESNO else round(q["answer"], 2)
            print(f"[{q['id']:3d}] {q['kind']:19s} gt={gt!s:6s} pred={r['pred']!s:6s} | {r['answer_text']!r}", flush=True)
            if args.show_response:
                print("      RESPONSE:", repr(r["response"]), flush=True)

    summarize(rows, out, rows[0]["split"] if rows else "?")
    print(f"\nWrote {out}/results.jsonl, summary.txt, marked/")


if __name__ == "__main__":
    main()
