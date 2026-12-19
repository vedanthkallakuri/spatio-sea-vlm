"""Depth-reasoning eval of Qwen2.5-VL and SpaceQwen on FLSea.

Samples 100 frames across all FLSea scenes (calibration excluded):
  - 50 binary questions:       two marked points, "which is farther?"  (GT from depth map)
  - 50 quantitative questions: one marked point,  "how far, in meters?"

Ground truth = median depth of a 9x9 patch around the point. A point is accepted only if the patch is
fully valid (depth > 0) and locally smooth, so we never ask about object edges or missing-depth regions.
Binary pairs must differ in depth by at least MIN_RATIO so the answer is unambiguous.

Note: FLSea depth maps are z-depth (along the optical axis), not Euclidean ray distance.
Off-center points can be ~10-20% farther along the ray than their z-depth.

    python scripts/evaluation/flsea_eval.py                    # raw images
    python scripts/evaluation/flsea_eval.py --images seaerra   # color-corrected images
    python scripts/evaluation/flsea_eval.py --model spaceqwen  # spatially fine-tuned checkpoint
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/mnt/workspace/datasets/FLSea/FLSea_VI/archive")
MODELS = {
    "qwen": "Qwen/Qwen2.5-VL-3B-Instruct",
    "spaceqwen": "remyxai/SpaceQwen2.5-VL-3B-Instruct",
}

MARGIN = 40          # keep points away from the image border (px)
PATCH = 4            # half-size of GT patch -> 9x9
MAX_REL_STD = 0.05   # patch std / median must be below this (rejects depth edges)
MIN_RATIO = 1.3      # binary pairs: farther / closer depth >= this
MIN_PIX_DIST = 150   # binary pairs: points at least this far apart in the image

FORMAT = ("\nGive the answer in this format:\n"
          "<think>your reasoning</think>\n"
          "<answer>{}</answer>")
Q_BINARY = ("Two points are marked on this underwater image with red dots labeled A and B. "
            "Which point is farther from the camera?" + FORMAT.format("A or B"))
Q_METRIC = ("A point is marked on this underwater image with a red dot labeled A. "
            "How far is point A from the camera, in meters?" + FORMAT.format("a single number in meters"))


# ---------------------------------------------------------------- data

def list_frames(root, images):
    """All (image_path, depth_path) pairs that have both files."""
    frames = []
    for scene in sorted(p for p in root.glob("*/*") if p.is_dir() and p.name != "calibration"):
        for dp in sorted((scene / "depth").glob("*_SeaErra_abs_depth.tif")):
            ts = dp.name.split("_")[0]
            ip = scene / "imgs" / f"{ts}.tiff" if images == "raw" else scene / "seaErra" / f"{ts}_SeaErra.tiff"
            if ip.exists():
                frames.append((scene.parent.name + "/" + scene.name, ip, dp))
    return frames


def replay_questions(path, root, images, counts):
    """Reuse the saved point coordinates, ground truth, and prompts on another host."""
    image_dir = "imgs" if images == "raw" else "seaErra"
    questions = []
    seen = {"binary": 0, "metric": 0}
    with path.open() as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            q = json.loads(line)
            kind = q.get("kind")
            if kind not in seen or "<answer>" not in q.get("prompt", ""):
                raise ValueError(f"{path}:{line_number}: expected a tagged FLSea point question")
            if counts[kind] is not None and seen[kind] >= counts[kind]:
                continue
            image = Path(q["image"])
            if image.parent.name != image_dir:
                raise ValueError(f"{path}:{line_number}: image does not match --images {images}")
            image = root / q["scene"] / image_dir / image.name
            if not image.is_file():
                raise ValueError(f"Missing replay image: {image}. Check --dataset-root.")
            depth_map = root / q["scene"] / "depth" / Path(q["depth_map"]).name
            question = {key: q[key] for key in ("id", "kind", "scene", "points", "depth", "answer", "prompt")}
            question.update(image=str(image), depth_map=str(depth_map))
            questions.append(question)
            seen[kind] += 1
    for kind, count in counts.items():
        if count is not None and seen[kind] < count:
            raise ValueError(f"Requested {count} {kind} questions but {path} contains only {seen[kind]}")
    return questions


def sample_frames(frames, n, rng):
    """Spread n frames evenly across scenes, random within each scene."""
    by_scene = {}
    for f in frames:
        by_scene.setdefault(f[0], []).append(f)
    scenes = sorted(by_scene)
    for s in scenes:
        rng.shuffle(by_scene[s])
    out, i = [], 0
    while len(out) < n:
        s = scenes[i % len(scenes)]
        if by_scene[s]:
            out.append(by_scene[s].pop())
        i += 1
    return out  # round-robin order: any prefix is balanced across scenes


def patch_depth(d, x, y):
    """Median depth of the patch at (x, y), or None if invalid / not smooth."""
    p = d[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1]
    if not np.all(np.isfinite(p)) or np.any(p <= 0):
        return None
    m = float(np.median(p))
    return m if p.std() / m < MAX_REL_STD else None


def good_points(d, rng, n=400):
    """Random smooth, valid points: list of (x, y, depth)."""
    h, w = d.shape
    pts = []
    for _ in range(n):
        x, y = rng.randint(MARGIN, w - MARGIN - 1), rng.randint(MARGIN, h - MARGIN - 1)
        z = patch_depth(d, x, y)
        if z is not None:
            pts.append((x, y, z))
    return pts


def make_binary(d, rng, a_is_far):
    pts = good_points(d, rng)
    rng.shuffle(pts)
    for i, p in enumerate(pts):
        for q in pts[i + 1:]:
            near, far = sorted([p, q], key=lambda t: t[2])
            if far[2] / near[2] >= MIN_RATIO and np.hypot(p[0] - q[0], p[1] - q[1]) >= MIN_PIX_DIST:
                a, b = (far, near) if a_is_far else (near, far)  # caller alternates -> exact 50/50 A/B
                return {"points": {"A": a[:2], "B": b[:2]}, "depth": {"A": a[2], "B": b[2]},
                        "answer": "A" if a is far else "B"}
    return None


def make_metric(d, rng):
    """Pick a target depth uniformly in the frame's depth range, so we don't only ask about the seafloor."""
    pts = good_points(d, rng)
    if not pts:
        return None
    zs = np.array([p[2] for p in pts])
    target = rng.uniform(np.percentile(zs, 5), np.percentile(zs, 95))
    x, y, z = pts[int(np.argmin(np.abs(zs - target)))]
    return {"points": {"A": (x, y)}, "depth": {"A": z}, "answer": z}


# ---------------------------------------------------------------- model

def draw_points(img, points):
    img = img.copy()
    dr = ImageDraw.Draw(img)
    r = max(6, min(img.size) // 80)
    font = ImageFont.load_default(size=r * 3)
    for label, (x, y) in points.items():
        dr.ellipse([x - r, y - r, x + r, y + r], fill="red", outline="black", width=2)
        dr.text((x + r + 3, y - 2 * r), label, fill="yellow", font=font, stroke_width=3, stroke_fill="black")
    return img


def load_model(model_id):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()
    return model, AutoProcessor.from_pretrained(model_id)


def ask(model, processor, image, question, max_new_tokens=32):
    import torch

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def extract_tag(s, tag):
    """Content of the last <tag>...</tag> in s, or None if the model didn't use the tag."""
    m = re.findall(rf"<{tag}>(.*?)</{tag}>", s, flags=re.S | re.I)
    return m[-1].strip() if m else None


def parse_letter(ans):
    m = re.fullmatch(r"\W*([AB])\W*", ans.upper()) if ans is not None else None
    return m.group(1) if m else None


def parse_meters(ans):
    if ans is None:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(cm|centimet|mm|millimet)?", ans.lower())
    if not m:
        return None
    v = float(m.group(1))
    unit = m.group(2) or ""
    return v / 100 if unit.startswith("c") else v / 1000 if unit.startswith("m") else v


# ---------------------------------------------------------------- main

def generate_questions(root, images, n_binary, n_metric, rng):
    frames = list_frames(root, images)
    if not frames:
        raise ValueError(f"No FLSea {images} image/depth pairs found under {root}. Check --dataset-root.")
    n_total = n_binary + n_metric
    pool = sample_frames(frames, len(frames), rng)  # whole pool in scene-balanced order; skip frames w/o valid points

    # Build questions first (one per frame), so the question set is fixed by the seed, independent of the model.
    questions = []
    for scene, ip, dp in pool:
        if len(questions) == n_total:
            break
        n_bin = sum(q["kind"] == "binary" for q in questions)
        kind = "binary" if n_bin < n_binary else "metric"
        d = np.array(Image.open(dp), dtype=np.float32)
        q = make_binary(d, rng, a_is_far=n_bin % 2 == 0) if kind == "binary" else make_metric(d, rng)
        if q is None:
            continue
        prompt = Q_BINARY if kind == "binary" else Q_METRIC
        q.update(kind=kind, scene=scene, image=str(ip), depth_map=str(dp), id=len(questions), prompt=prompt)
        questions.append(q)
    print(f"{len(questions)} questions from {len({q['image'] for q in questions})} frames, "
          f"{len({q['scene'] for q in questions})} scenes ({len(frames)} frames available)")
    return questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="qwen")
    ap.add_argument("--dataset-root", type=Path, default=ROOT, help="FLSea_VI archive directory")
    ap.add_argument("--images", choices=["raw", "seaerra"], default="raw")
    ap.add_argument("--n-binary", type=int, help="Binary question count (default: 50 when sampling, all when replaying)")
    ap.add_argument("--n-metric", type=int, help="Metric question count (default: 50 when sampling, all when replaying)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--questions-from", type=Path, help="Replay questions from a tagged FLSea results.jsonl")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    counts = {"binary": args.n_binary, "metric": args.n_metric}
    if any(count is not None and count < 0 for count in counts.values()):
        ap.error("question counts must be nonnegative")
    prefix = "flsea" if args.model == "qwen" else "flsea_spaceqwen"
    out = args.out or Path(f"results/{prefix}_{args.images}_seed{args.seed}")
    results_path = out / "results.jsonl"
    try:
        if args.questions_from:
            if args.questions_from.resolve() == results_path.resolve():
                ap.error("--out would overwrite --questions-from. Choose another output directory.")
            questions = replay_questions(args.questions_from, args.dataset_root, args.images, counts)
        else:
            n_binary = 50 if args.n_binary is None else args.n_binary
            n_metric = 50 if args.n_metric is None else args.n_metric
            questions = generate_questions(args.dataset_root, args.images, n_binary, n_metric, random.Random(args.seed))
    except (OSError, KeyError, ValueError) as error:
        ap.error(str(error))
    if not questions:
        ap.error("No usable questions selected")

    model_id = MODELS[args.model]
    print(f"Running {model_id} on {len(questions)} questions")
    model, processor = load_model(model_id)
    (out / "marked").mkdir(parents=True, exist_ok=True)
    with results_path.open("w") as f:
        for q in questions:
            img = draw_points(Image.open(q["image"]).convert("RGB"), q["points"])
            img.save(out / "marked" / f"{q['id']:03d}_{q['kind']}.jpg", quality=90)
            q["model"] = model_id
            q["response"] = ask(model, processor, img, q["prompt"], max_new_tokens=512)
            q["think"] = extract_tag(q["response"], "think")
            q["answer_text"] = extract_tag(q["response"], "answer")  # None -> model ignored the format
            q["pred"] = (parse_letter if q["kind"] == "binary" else parse_meters)(q["answer_text"])
            f.write(json.dumps(q) + "\n")
            print(f"[{q['id']:3d}] {q['kind']:6s} gt={q['answer'] if q['kind'] == 'binary' else round(q['answer'], 2)!s:6s} "
                  f"pred={q['pred']!s:6s} | {q['answer_text']!r}")

    summarize(questions, out, "Qwen" if args.model == "qwen" else "SpaceQwen")


def summarize(questions, out, model_name="Qwen"):
    lines = []
    fmt = sum(q["answer_text"] is not None for q in questions)
    lines.append(f"FORMAT: <answer> tags present in {fmt}/{len(questions)} responses "
                 f"(no tag / unparseable answer counts as wrong for binary, is excluded for metric)\n")
    b = [q for q in questions if q["kind"] == "binary"]
    if b:
        correct = sum(q["pred"] == q["answer"] for q in b)
        unparsed = sum(q["pred"] is None for q in b)
        always_a = sum(q["answer"] == "A" for q in b)
        lines += [f"BINARY (n={len(b)})",
                  f"  accuracy:        {correct / len(b):.1%}  ({correct}/{len(b)})",
                  f"  no valid answer: {unparsed}",
                  f"  answered A/B:    {sum(q['pred'] == 'A' for q in b)}/{sum(q['pred'] == 'B' for q in b)}"
                  f"   (GT A/B: {always_a}/{len(b) - always_a}; chance = 50%)"]

    m = [q for q in questions if q["kind"] == "metric"]
    if m:
        ok = [q for q in m if q["pred"] is not None and q["pred"] > 0]
        gt = np.array([q["answer"] for q in ok])
        pr = np.array([q["pred"] for q in ok])
        all_gt = np.array([q["answer"] for q in m])
        const = np.median(all_gt)  # oracle constant-guess baseline

        def metrics(p, g):
            ratio = np.maximum(p / g, g / p)
            return (np.mean(np.abs(p - g) / g), np.median(np.abs(p - g)), np.mean(ratio < 1.25),
                    np.corrcoef(p, g)[0, 1] if len(g) > 1 and p.std() > 0 else float("nan"))

        lines.append(f"\nMETRIC (n={len(m)}, parsed={len(ok)}; GT range {all_gt.min():.2f}-{all_gt.max():.2f} m, "
                     f"median {const:.2f} m)")
        lines.append(f"  {'':22s} {'AbsRel':>7s} {'MedAE(m)':>9s} {'d<1.25':>7s} {'Pearson':>8s}")
        if len(ok):
            lines.append("  {:22s} {:7.3f} {:9.2f} {:7.1%} {:8.3f}".format(model_name, *metrics(pr, gt)))
        lines.append("  {:22s} {:7.3f} {:9.2f} {:7.1%} {:>8s}".format(
            "const=median GT", *metrics(np.full_like(all_gt, const), all_gt)[:3], "-"))

    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"\nWrote {out}/results.jsonl, summary.txt, marked/")


if __name__ == "__main__":
    main()
