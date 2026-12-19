"""SpatialVLM-style spatial QA on FLSea, about detected objects, plus Qwen2.5-VL evaluation.

Question types (3 SpatialVLM-style templates each, picked at random):
  quantitative: camera_distance, distance (A<->B), vertical_distance, horizontal_distance, width
  yes/no:       behind, front

Pipeline per frame (frames come from a split CSV, see make_splits.py):
  1. Grounding DINO + SAM2 on the seaErra frame -> object masks          (flsea_object_eval.ObjectFinder)
  2. Back-project each mask with the region's camera intrinsics + GT depth -> object point cloud
  3. "Up" = gravity from the IMU accelerometer (averaged around the frame time), rotated into the camera frame
     with the Kalibr camera-IMU extrinsics. Vertical = along up; horizontal = in the plane perpendicular to it.
  4. GT: distance = between object centroids (median of points); width = 5-95th pct extent of the object's
     points along its main horizontal axis; behind/front = median z-depth, with a clear margin.

Every image in the split is used: each image gets one question for every type it supports
(pair types need 2 usable objects, width needs an object not cut off by the border, behind/front need a
clearly depth-ordered pair). Images with no question are listed in frames.jsonl with the reason.

Each question stores the prompt sent to the model, the numeric/yes-no GT, and a SpatialVLM-style
natural-language answer (gt_text) so the same file can be used as SFT data later.

    python scripts/dataset/spatial_qa.py --split test                      # build + evaluate
    python scripts/dataset/spatial_qa.py --split train --questions-only    # just build QA data
    python scripts/dataset/spatial_qa.py --questions results/spatial_test_seed0/questions.jsonl --out results/other_model
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets scripts/<folder>/ modules import each other
from dataset import flsea_object_eval as fo
from evaluation import flsea_eval as fe

DATASETS = Path("/mnt/workspace/datasets")
ARCHIVE = DATASETS / "FLSea/FLSea_VI/archive"
CALIB = {"canyons": ARCHIVE / "canyons/calibration/calibration_seaErra_imu_interp-kalibr-results-imucam.txt",
         "red_sea": ARCHIVE / "red_sea/calibration/calibration_imu-kalibr-results-imucam.txt"}

IMU_WINDOW = 0.5          # s; average accelerometer over +-this around the frame to suppress motion
MIN_PAIR_DIST = 0.2       # m; don't ask numeric pair questions whose GT is ~0 (relative error explodes)
MIN_WIDTH = 0.1           # m
BORDER = 5                # px; objects touching the image border are cut off -> no width questions

# ---------------------------------------------------------------- templates (from SpatialVLM, 3 per type)

TEMPLATES = {
    "camera_distance": {
        "q": ["How far is [A] from the camera?",
              "What is the distance from the camera to [A]?",
              "How far away from the camera is [A]?"],
        "a": ["[A] is [X] from the camera.", "The distance from the camera to [A] is [X].", "[X]"]},
    "distance": {
        "q": ["What is the distance between [A] and [B]?",
              "How far apart are [A] and [B]?",
              "Can you give me an estimation of the distance between [A] and [B]?"],
        "a": ["[A] and [B] are [X] apart.", "A distance of [X] exists between [A] and [B].", "[X]"]},
    "vertical_distance": {
        "q": ["What is the vertical distance between [A] and [B]?",
              "How far apart are [A] and [B] vertically?",
              "Estimate the vertical distance between [A] and [B]."],
        "a": ["[A] and [B] are [X] apart vertically.", "A vertical distance of [X] exists between [A] and [B].",
              "[X]"]},
    "horizontal_distance": {
        "q": ["What is the horizontal distance between [A] and [B]?",
              "How far apart are [A] and [B] horizontally?",
              "Measure the horizontal distance from [A] to [B]."],
        "a": ["[A] and [B] are [X] apart horizontally.",
              "A horizontal distance of [X] exists between [A] and [B].", "[X]"]},
    "width": {
        "q": ["What is the width of [A]?", "How wide is [A]?", "What is the approximate width of [A]?"],
        "a": ["The width of [A] is [X].", "[A] is [X] wide.", "[X]"]},
    "behind": {
        "q": ["Is [A] behind [B]?", "Is [A] further from the camera compared to [B]?", "Does [A] lie behind [B]?"],
        "true": ["Yes, [A] is behind [B].", "Yes, [A] is further from the viewer.", "Yes."],
        "false": ["No, [A] is in front of [B].", "No, [A] is closer to the viewer.", "No."]},
    "front": {
        "q": ["Is [A] in front of [B]?", "Is [A] closer to the camera compared to [B]?",
              "Does [A] lie in front of [B]?"],
        "true": ["Yes, [A] is in front of [B].", "Yes, [A] is closer to the viewer.", "Yes."],
        "false": ["No, [A] is behind [B].", "No, [A] is further from the viewer.", "No."]},
}
NUMERIC = ["camera_distance", "distance", "vertical_distance", "horizontal_distance", "width"]
YESNO = ["behind", "front"]
KINDS = NUMERIC + YESNO

INTRO = {1: "An object in this underwater image is outlined with a box labeled A. ",
         2: "Two objects in this underwater image are outlined with boxes labeled A and B. "}
FORMAT = {"numeric": fe.FORMAT.format("a single number in meters"), "yesno": fe.FORMAT.format("yes or no")}


def ref(o, label):
    return f"the {o['name']} in box {label}"


def fill(template, objs, x=None):
    s = template.replace("[A]", ref(objs["A"], "A"))
    if "B" in objs:
        s = s.replace("[B]", ref(objs["B"], "B"))
    if x is not None:
        s = s.replace("[X]", x)
    return s[0].upper() + s[1:]


def human_meters(v):
    return f"{round(v * 100)} centimeters" if v < 1 else f"{v:.2f} meters"


# ---------------------------------------------------------------- geometry

def load_calib(path):
    txt = path.read_text()
    f = [float(v) for v in re.search(r"Focal length: \[([^\]]+)\]", txt).group(1).split(",")]
    c = [float(v) for v in re.search(r"Principal point: \[([^\]]+)\]", txt).group(1).split(",")]
    block = txt[txt.index("T_ci:"):]
    mat = block[block.index("[["):block.index("]]") + 2]
    T_ci = np.array([float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", mat)]).reshape(4, 4)
    m = re.search(r"timeshift cam0 to imu0: \[s\] \(t_imu = t_cam \+ shift\)\s*\n\s*(-?\d+\.\d+)", txt)
    return {"fx": f[0], "fy": f[1], "cx": c[0], "cy": c[1], "R_ci": T_ci[:3, :3],
            "shift": float(m.group(1)) if m else 0.0}


class Gravity:
    """Unit 'up' vector in camera coordinates for a frame, from the scene's IMU accelerometer."""

    def __init__(self):
        self.imu = {}

    def up(self, scene_dir, t_cam, calib):
        if scene_dir not in self.imu:
            a = np.loadtxt(scene_dir / "imu.txt", delimiter=",", comments="#")
            self.imu[scene_dir] = (a[:, 0], a[:, 4:7])
        t, acc = self.imu[scene_dir]
        t_imu = t_cam + calib["shift"]
        sel = np.abs(t - t_imu) <= IMU_WINDOW
        if not sel.any():
            return None
        a = acc[sel].mean(0)  # at rest the accelerometer reads +g pointing *up*
        up = calib["R_ci"] @ (a / np.linalg.norm(a))
        return up / np.linalg.norm(up)


def object_geometry(obj, mask, depth, calib, up):
    """Add 3D centroid (camera frame), height along up, horizontal position and width to obj."""
    ys, xs = np.nonzero(mask & (depth > 0))
    z = depth[ys, xs]
    pts = np.stack([(xs - calib["cx"]) / calib["fx"] * z, (ys - calib["cy"]) / calib["fy"] * z, z], 1)
    # horizontal basis: camera x projected onto the plane perpendicular to up
    e1 = np.array([1.0, 0, 0]) - up[0] * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    centroid = np.median(pts, 0)
    hor = pts @ np.stack([e1, e2], 1)
    hor_c = hor - np.median(hor, 0)
    # main horizontal axis via PCA; width = robust extent along it
    _, _, vt = np.linalg.svd(hor_c[:: max(1, len(hor_c) // 5000)], full_matrices=False)
    proj = hor_c @ vt[0]
    width = float(np.percentile(proj, 95) - np.percentile(proj, 5))
    h, w = mask.shape
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    obj.update(centroid=centroid.tolist(), height=float(centroid @ up), horiz=(centroid @ np.stack([e1, e2], 1)).tolist(),
               width=width, touches_border=bool(x0 < BORDER or y0 < BORDER or x1 > w - 1 - BORDER or y1 > h - 1 - BORDER))


# ---------------------------------------------------------------- question generation

def unambiguous_order(o1, o2):
    """(near, far) if one object is clearly farther (same rule as flsea_object_eval), else None."""
    near, far = sorted([o1, o2], key=lambda o: o["depth"])
    if (far["depth"] / near["depth"] >= fo.MIN_RATIO and near["p90"] < far["p10"]
            and fo.iou(near["box"], far["box"]) <= fo.MAX_PAIR_IOU):
        return near, far
    return None


def pairs(objs, rng):
    ps = [(objs[i], objs[j]) for i in range(len(objs)) for j in range(i + 1, len(objs))
          if fo.iou(objs[i]["box"], objs[j]["box"]) <= fo.MAX_PAIR_IOU]
    rng.shuffle(ps)
    return ps


def make_question(kind, objs, rng, want_yes=None):
    """Returns (objects {A, B?}, gt value) or None if this frame can't support this question type."""
    if kind == "camera_distance":
        o = rng.choice(objs)
        return {"A": o}, o["depth"]
    if kind == "width":
        cands = [o for o in objs if not o["touches_border"] and o["width"] >= MIN_WIDTH]
        if not cands:
            return None
        o = rng.choice(cands)
        return {"A": o}, o["width"]
    for a, b in pairs(objs, rng):
        if kind == "distance":
            v = float(np.linalg.norm(np.subtract(a["centroid"], b["centroid"])))
        elif kind == "vertical_distance":
            v = abs(a["height"] - b["height"])
        elif kind == "horizontal_distance":
            v = float(np.linalg.norm(np.subtract(a["horiz"], b["horiz"])))
        else:  # behind / front
            order = unambiguous_order(a, b)
            if order is None:
                continue
            near, far = order
            # "Is A behind B?" is yes iff A is the far one; "Is A in front of B?" is yes iff A is the near one
            a_far = want_yes if kind == "behind" else not want_yes
            return ({"A": far, "B": near} if a_far else {"A": near, "B": far}), ("yes" if want_yes else "no")
        if v >= MIN_PAIR_DIST:
            return {"A": a, "B": b}, v
    return None


def render(kind, objs, gt, rng):
    t = TEMPLATES[kind]
    q = fill(rng.choice(t["q"]), objs)
    prompt = INTRO[len(objs)] + q + FORMAT["numeric" if kind in NUMERIC else "yesno"]
    if kind in NUMERIC:
        gt_text = fill(rng.choice(t["a"]), objs, human_meters(gt))
    else:
        gt_text = fill(rng.choice(t["true" if gt == "yes" else "false"]), objs)
    return q, prompt, gt_text


# ---------------------------------------------------------------- build

def read_split(split, csv_path=None):
    path = Path(csv_path or Path(__file__).resolve().parents[2] / "splits" / f"{split}.csv")
    with open(path) as f:
        return list(csv.DictReader(f))


def scene_balanced(rows, rng):
    by = {}
    for r in rows:
        by.setdefault(f"{r['region']}/{r['scene']}", []).append(r)
    for v in by.values():
        rng.shuffle(v)
    out, keys = [], sorted(by)
    while any(by.values()):
        for k in keys:
            if by[k]:
                out.append(by[k].pop())
    return out


def build(args, rng, out):
    """Every image in the split: ask one question for EVERY category the image supports (up to 7).
    Images that yield no question are logged in frames.jsonl with the reason."""
    rows = read_split(args.split, args.split_csv)
    if args.max_images:
        rows = scene_balanced(rows, rng)[:args.max_images]
    calibs = {k: load_calib(v) for k, v in CALIB.items()}
    gravity = Gravity()
    finder = fo.ObjectFinder()
    n_yes = {k: 0 for k in YESNO}
    n_asked = {k: 0 for k in YESNO}
    questions, frames = [], []
    for i, r in enumerate(rows):
        rec = {"image": r["raw_path"], "scene": r["scene"], "timestamp": r["timestamp"], "objects": [],
               "asked": [], "unsupported": [], "skip_reason": None}
        frames.append(rec)
        img_path, depth_path = DATASETS / r["raw_path"], DATASETS / r["depth_path"]
        calib = calibs[r["region"]]
        up = gravity.up(ARCHIVE / r["region"] / r["scene"], int(r["timestamp"]) / 1e7, calib)
        if up is None:
            rec["skip_reason"] = "no IMU data near this frame"
            continue
        depth = np.array(Image.open(depth_path), dtype=np.float32)
        objs, masks = finder.objects(Image.open(DATASETS / r["seaerra_path"]).convert("RGB"), depth)
        rec["objects"] = [f"{o['name']}@{o['depth']:.2f}m" for o in objs]
        if not objs:
            rec["skip_reason"] = "no usable objects (none detected, or none with reliable depth)"
            continue
        for o, m in zip(objs, masks):
            object_geometry(o, m, depth, calib, up)
        for kind in KINDS:
            # yes/no: alternate the intended answer within each type; if the frame can't give that answer
            # (e.g. only one clearly-ordered pair), the question is still asked with the other answer.
            want_yes = None
            if kind in YESNO:
                want_yes = n_yes[kind] <= n_asked[kind] - n_yes[kind]
            res = make_question(kind, objs, rng, want_yes)
            if res is None:
                rec["unsupported"].append(kind)
                continue
            qobjs, gt = res
            if kind in YESNO:
                n_asked[kind] += 1
                n_yes[kind] += gt == "yes"
            q, prompt, gt_text = render(kind, qobjs, gt, rng)
            qid = len(questions)
            questions.append({
                "id": qid, "kind": kind, "split": args.split, "region": r["region"], "scene": r["scene"],
                "timestamp": r["timestamp"], "image": r["raw_path"], "depth_map": r["depth_path"],
                "question": q, "prompt": prompt, "answer": gt, "gt_text": gt_text,
                "objects": {k: {f: v[f] for f in ("name", "box", "score", "depth", "centroid", "height", "width")}
                            for k, v in qobjs.items()},
                "up_cam": up.tolist()})
            rec["asked"].append(kind)
            fo.draw_boxes(Image.open(img_path).convert("RGB"), qobjs).save(
                out / "marked" / f"{qid:04d}_{kind}.jpg", quality=90)
        if not rec["asked"]:
            rec["skip_reason"] = "objects found, but no question type could be asked"
        print(f"  [{i + 1:3d}/{len(rows)}] {r['scene']:15s} objects={len(objs)} asked={len(rec['asked'])} "
              f"{rec['asked']}")
    del finder
    torch.cuda.empty_cache()

    with open(out / "frames.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in frames)
    used = [r for r in frames if r["asked"]]
    lines = [f"split={args.split}: {len(frames)} images, {len(used)} with questions, "
             f"{len(frames) - len(used)} skipped, {len(questions)} questions",
             "questions per image: " + ", ".join(
                 f"{k}->{v} images" for k, v in sorted(__import__('collections').Counter(
                     len(r['asked']) for r in used).items())),
             "skip reasons: " + ", ".join(f"{v}x '{k}'" for k, v in __import__('collections').Counter(
                 r["skip_reason"] for r in frames if r["skip_reason"]).items()),
             "questions per type: " + ", ".join(f"{k}={sum(q['kind'] == k for q in questions)}" for k in KINDS),
             "yes/no GT balance: " + ", ".join(f"{k} yes={n_yes[k]}/{n_asked[k]}" for k in YESNO)]
    (out / "dataset_stats.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    return questions


# ---------------------------------------------------------------- evaluate

def parse_yesno(ans):
    if ans is None:
        return None
    m = re.match(r"\W*(yes|no)\b", ans.lower())
    return m.group(1) if m else None


def summarize(questions, out):
    lines = [f"split={questions[0]['split']}  n={len(questions)}  "
             f"<answer> tag present: {sum(q.get('answer_text') is not None for q in questions)}/{len(questions)}", ""]
    lines.append(f"{'NUMERIC':20s} {'n':>3s} {'parsed':>6s} {'AbsRel':>7s} {'MedAE':>6s} {'d<1.25':>7s} "
                 f"{'Pearson':>7s} | {'const AbsRel':>12s} {'const d<1.25':>12s} | {'SI AbsRel':>9s} {'SI d<1.25':>9s}")
    for kind in NUMERIC:
        qs = [q for q in questions if q["kind"] == kind]
        if not qs:
            continue
        ok = [q for q in qs if q["pred"] is not None and q["pred"] > 0]
        g_all = np.array([q["answer"] for q in qs])
        c = np.median(g_all)  # oracle constant baseline: median GT of this type
        c_rel = np.mean(np.abs(c - g_all) / g_all)
        c_d = np.mean(np.maximum(c / g_all, g_all / c) < 1.25)
        if ok:
            g, p = np.array([q["answer"] for q in ok]), np.array([q["pred"] for q in ok])
            rel, mae = np.mean(np.abs(p - g) / g), np.median(np.abs(p - g))
            d = np.mean(np.maximum(p / g, g / p) < 1.25)
            r = np.corrcoef(p, g)[0, 1] if len(g) > 2 and p.std() > 0 else float("nan")
            # scale-invariant: rescale predictions per scene by median(gt/pred), so a per-scene scale error in the
            # GT depth maps (see flsea_depth_scale_check.py) can't help or hurt a model
            scenes = np.array([q["scene"] for q in ok])
            s = np.ones_like(p)
            for sc in set(scenes):
                s[scenes == sc] = np.median(g[scenes == sc] / p[scenes == sc])
            ps = p * s
            si_rel, si_d = np.mean(np.abs(ps - g) / g), np.mean(np.maximum(ps / g, g / ps) < 1.25)
            lines.append(f"{kind:20s} {len(qs):3d} {len(ok):6d} {rel:7.2f} {mae:6.2f} {d:7.1%} {r:7.2f} | "
                         f"{c_rel:12.2f} {c_d:12.1%} | {si_rel:9.2f} {si_d:9.1%}")
        else:
            lines.append(f"{kind:20s} {len(qs):3d} {0:6d} {'-':>7s} {'-':>6s} {'-':>7s} {'-':>7s} | "
                         f"{c_rel:12.2f} {c_d:12.1%} | {'-':>9s} {'-':>9s}")
    lines.append("")
    lines.append(f"{'YES/NO':20s} {'n':>3s} {'acc':>6s} {'said yes':>9s} {'GT yes':>7s} {'invalid':>7s}   (chance 50%)")
    for kind in YESNO:
        qs = [q for q in questions if q["kind"] == kind]
        if not qs:
            continue
        acc = np.mean([q["pred"] == q["answer"] for q in qs])
        lines.append(f"{kind:20s} {len(qs):3d} {acc:6.1%} {sum(q['pred'] == 'yes' for q in qs):9d} "
                     f"{sum(q['answer'] == 'yes' for q in qs):7d} {sum(q['pred'] is None for q in qs):7d}")
    lines.append("\nAbsRel = mean |pred-gt|/gt;  MedAE = median |pred-gt| (m);  d<1.25 = % within 25% of GT;\n"
                 "const = always answering the median GT of that type (a model should beat this);\n"
                 "SI = scale-invariant: predictions rescaled per scene by median(gt/pred) (insensitive to GT scale).")
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--split-csv", default=None, help="override the CSV path")
    ap.add_argument("--max-images", type=int, default=None,
                    help="only use this many images (scene-balanced sample) - for quick tests; default: all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--questions-only", action="store_true")
    ap.add_argument("--model", choices=fe.MODELS, default="qwen", help="checkpoint to evaluate (see flsea_eval.MODELS)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir to apply on top of --model")
    ap.add_argument("--limit", type=int, default=None, help="evaluate a fixed random subset of this many questions")
    ap.add_argument("--questions", default=None,
                    help="reuse a saved questions.jsonl (and its marked/ images) instead of rebuilding, so every "
                         "model/run is scored on exactly the same questions")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if args.questions:
        qfile = Path(args.questions)
        questions = [json.loads(l) for l in open(qfile)]
        out = Path(args.out or qfile.parent)
        marked = qfile.parent / "marked"
    else:
        out = Path(args.out or f"results/spatial_{args.split}_seed{args.seed}")
        marked = out / "marked"
        marked.mkdir(parents=True, exist_ok=True)
        questions = build(args, rng, out)
        with open(out / "questions.jsonl", "w") as f:
            f.writelines(json.dumps(q) + "\n" for q in questions)
    out.mkdir(parents=True, exist_ok=True)
    if args.questions_only:
        return

    model, processor = fe.load_model(fe.MODELS[args.model])
    model_name = fe.MODELS[args.model]
    if args.adapter:  # LoRA adapter from grpo_train.py / sft_train.py
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
        model_name += f" + {args.adapter}"
    if args.limit:  # quick check on a fixed subset (same subset every time)
        questions = random.Random(0).sample(questions, min(args.limit, len(questions)))
    with open(out / "results.jsonl", "w") as f:
        for q in questions:
            img = Image.open(marked / f"{q['id']:04d}_{q['kind']}.jpg")
            q["model"] = model_name
            q["response"] = fe.ask(model, processor, img, q["prompt"], max_new_tokens=512)
            q["answer_text"] = fe.extract_tag(q["response"], "answer")
            q["pred"] = fe.parse_meters(q["answer_text"]) if q["kind"] in NUMERIC else parse_yesno(q["answer_text"])
            f.write(json.dumps(q) + "\n")
            gt = q["answer"] if isinstance(q["answer"], str) else round(q["answer"], 2)
            print(f"[{q['id']:3d}] {q['kind']:19s} gt={gt!s:6s} pred={q['pred']!s:6s} | {q['answer_text']!r}")
    summarize(questions, out)


if __name__ == "__main__":
    main()
