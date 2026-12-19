"""Object-centric depth eval of Qwen2.5-VL on FLSea.

Instead of random pixels, questions refer to detected objects:
  1. Grounding DINO detects objects on the color-corrected (seaErra) frame (detection works much better there).
  2. SAM2 turns each box into a mask; object depth = median GT depth over the (eroded) mask.
  3. Questions are asked about objects outlined by labeled boxes:
       - binary: "Which is farther from the camera: the rock (A) or the pier pillar (B)?"
       - metric: "How far is the concrete block (A) from the camera, in meters?"

Fish/divers are never used: they move, so the SfM depth maps don't contain them.

    python scripts/dataset/flsea_object_eval.py                  # model sees raw images
    python scripts/dataset/flsea_object_eval.py --images seaerra # model sees color-corrected images

Outputs in results/objects_<images>_seed<seed>/:
  results.jsonl, summary.txt, marked/ (what the model saw), debug/ (masks + GT depth, for checking GT)
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets scripts/<folder>/ modules import each other
from evaluation import flsea_eval as fe

DET_MODEL = "IDEA-Research/grounding-dino-base"
SAM_MODEL = "facebook/sam2.1-hiera-large"

# Detector prompt (phrased for Grounding DINO) and how its returned phrases map to the names used in questions.
# Order matters: the first keyword found in the returned phrase wins (GDINO sometimes merges phrases).
DET_PROMPT = ["large rock", "boulder", "coral", "pipe", "pier pillar", "metal table frame",
              "white paper sign", "tape measure reel", "cinder block", "fish", "diver"]
CANONICAL = [("fish", None), ("diver", None),                       # dynamic -> discard
             ("reel", "tape measure reel"), ("paper", "marker board"), ("sign", "marker board"),
             ("block", "concrete block"), ("cinder", "concrete block"),
             ("pillar", "pier pillar"), ("pipe", "pipe"), ("table", "coral table frame"),
             ("frame", "coral table frame"), ("coral", "coral"), ("boulder", "rock"), ("rock", "rock")]

BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.2
MIN_AREA, MAX_AREA = 0.008, 0.35   # box area as fraction of image (tiny boxes were mostly false positives)
NMS_IOU = 0.5
MAX_DEPTH = 8.0                     # m; beyond this objects are barely visible and GT is less reliable
MIN_VALID = 0.5                     # fraction of mask pixels with valid depth
MAX_SPREAD = 0.5                    # (p90 - p10) / median of mask depth; rejects objects spanning a big depth range
MIN_RATIO = 1.3                     # binary: farther / closer median depth
MAX_PAIR_IOU = 0.1                  # binary: the two boxes must not overlap much

FORMAT = fe.FORMAT
Q_BINARY = ("Two objects in this underwater image are outlined with labeled boxes: "
            "box A contains {a} and box B contains {b}. Which object is farther from the camera?"
            + FORMAT.format("A or B"))
Q_METRIC = ("An object in this underwater image is outlined with a box labeled A: it is {a}. "
            "How far is this object from the camera, in meters?" + FORMAT.format("a single number in meters"))

COLORS = {"A": "red", "B": "cyan"}


def article(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def canonical(phrase):
    """Question name for a detector phrase. None if dynamic, unrecognized, or ambiguous
    (GDINO sometimes merges prompts, e.g. "large rock cinder block": we can't trust which one it is)."""
    names = [name for key, name in CANONICAL if key in phrase]
    if not names or names[0] is None or len(set(names)) > 1:
        return None
    return names[0]


def erode(mask, r=3):
    """Binary erosion with a (2r+1)x(2r+1) square, via min-pooling."""
    t = torch.from_numpy(mask).float()[None, None]
    return (-torch.nn.functional.max_pool2d(-t, 2 * r + 1, stride=1, padding=r))[0, 0].bool().numpy()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


class ObjectFinder:
    def __init__(self, device="cuda", sam=True):
        self.device = device
        self.dp = AutoProcessor.from_pretrained(DET_MODEL)
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(DET_MODEL).to(device).eval()
        if sam:  # sam=False: detection only (detect() works, masks()/objects() don't)
            self.sp = Sam2Processor.from_pretrained(SAM_MODEL)
            self.sam = Sam2Model.from_pretrained(SAM_MODEL).to(device).eval()

    @torch.inference_mode()
    def detect(self, img):
        inp = self.dp(images=img, text=". ".join(DET_PROMPT) + ".", return_tensors="pt").to(self.device)
        r = self.dp.post_process_grounded_object_detection(
            self.det(**inp), inp.input_ids, threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
            target_sizes=[img.size[::-1]])[0]
        w, h = img.size
        dets = []
        for box, score, phrase in sorted(zip(r["boxes"].tolist(), r["scores"].tolist(), r["text_labels"]),
                                         key=lambda t: -t[1]):
            name = canonical(phrase)  # None for dynamic or unrecognized phrases
            area = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
            # Dynamic objects still suppress overlapping boxes (so a fish isn't re-labeled "coral"), then get dropped.
            if any(iou(box, d["box"]) > NMS_IOU for d in dets):
                continue
            dets.append({"box": [round(v, 1) for v in box], "score": round(score, 3), "phrase": phrase,
                         "name": name, "area": round(area, 4)})
        return [d for d in dets if d["name"] and MIN_AREA <= d["area"] <= MAX_AREA]

    @torch.inference_mode()
    def masks(self, img, boxes):
        inp = self.sp(images=img, input_boxes=[boxes], return_tensors="pt").to(self.device)
        out = self.sam(**inp, multimask_output=False)
        m = self.sp.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]
        return m[:, 0].numpy().astype(bool)  # (n_boxes, H, W)

    def objects(self, det_img, depth):
        """Detected static objects with mask-based GT depth; drops those whose depth is unreliable."""
        dets = self.detect(det_img)
        if not dets:
            return [], None
        masks = self.masks(det_img, [d["box"] for d in dets])
        keep, kept_masks = [], []
        for d, m in zip(dets, masks):
            core = erode(m, 3)  # stay off the boundary, where depth bleeds into background
            if core.sum() < 50:
                continue
            z = depth[core]
            valid = z[z > 0]
            if valid.size / z.size < MIN_VALID:
                continue
            p10, med, p90 = np.percentile(valid, [10, 50, 90])
            if (p90 - p10) / med > MAX_SPREAD or med > MAX_DEPTH:
                continue
            d.update(depth=float(med), p10=float(p10), p90=float(p90), valid_frac=round(valid.size / z.size, 3),
                     mask_px=int(core.sum()))
            keep.append(d)
            kept_masks.append(core)
        return keep, (np.stack(kept_masks) if kept_masks else None)


# ---------------------------------------------------------------- questions

def make_binary(objs, rng, a_is_far):
    pairs = [(i, j) for i in range(len(objs)) for j in range(i + 1, len(objs))]
    rng.shuffle(pairs)
    # Prefer pairs of different categories: "the rock vs the pillar" is a more natural question.
    pairs.sort(key=lambda p: objs[p[0]]["name"] == objs[p[1]]["name"])
    for i, j in pairs:
        near, far = sorted([objs[i], objs[j]], key=lambda o: o["depth"])
        if (far["depth"] / near["depth"] >= MIN_RATIO and near["p90"] < far["p10"]
                and iou(near["box"], far["box"]) <= MAX_PAIR_IOU):
            a, b = (far, near) if a_is_far else (near, far)
            return {"objects": {"A": a, "B": b}, "answer": "A" if a is far else "B",
                    "prompt": Q_BINARY.format(a=article(a["name"]), b=article(b["name"]))}
    return None


def make_metric(objs, rng):
    o = rng.choice(objs)
    return {"objects": {"A": o}, "answer": o["depth"], "prompt": Q_METRIC.format(a=article(o["name"]))}


def draw_boxes(img, objects):
    img = img.copy()
    dr = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    for label, o in objects.items():
        x0, y0, x1, y1 = o["box"]
        dr.rectangle([x0, y0, x1, y1], outline=COLORS[label], width=4)
        ty = y0 - 26 if y0 > 30 else y0 + 4
        dr.text((x0 + 4, ty), label, fill=COLORS[label], font=font, stroke_width=3, stroke_fill="black")
    return img


def draw_debug(img, objs, masks, q):
    """All kept objects with masks and GT depth; the question's objects are boxed."""
    arr = np.array(img).astype(np.float32)
    rng = np.random.default_rng(0)
    for m in (masks if masks is not None else []):
        arr[m] = 0.5 * arr[m] + 0.5 * rng.integers(60, 255, 3)
    out = draw_boxes(Image.fromarray(arr.astype(np.uint8)), q["objects"])
    dr = ImageDraw.Draw(out)
    for o in objs:
        dr.text((o["box"][0] + 4, o["box"][3] - 18), f"{o['name']} {o['depth']:.2f}m", fill="yellow",
                font=ImageFont.load_default(size=14), stroke_width=2, stroke_fill="black")
    return out


def build_questions(args, rng, out):
    frames = fe.list_frames(args.images)
    pool = fe.sample_frames(frames, len(frames), rng)
    finder = ObjectFinder()
    questions, tried = [], 0
    n_total = args.n_binary + args.n_metric
    for scene, ip, dp in pool:
        if len(questions) == n_total:
            break
        tried += 1
        n_bin = sum(q["kind"] == "binary" for q in questions)
        kind = "binary" if n_bin < args.n_binary else "metric"
        det_path = ip if args.images == "seaerra" else dp.parent.parent / "seaErra" / f"{ip.stem}_SeaErra.tiff"
        if not det_path.exists():
            continue
        depth = np.array(Image.open(dp), dtype=np.float32)
        objs, masks = finder.objects(Image.open(det_path).convert("RGB"), depth)
        if not objs:
            continue
        q = make_binary(objs, rng, a_is_far=n_bin % 2 == 0) if kind == "binary" else make_metric(objs, rng)
        if q is None:
            continue
        q.update(kind=kind, scene=scene, image=str(ip), depth_map=str(dp), detect_image=str(det_path),
                 id=len(questions), n_objects=len(objs))
        draw_debug(Image.open(ip).convert("RGB"), objs, masks, q).save(
            out / "debug" / f"{q['id']:03d}_{kind}.jpg", quality=85)
        questions.append(q)
        names = " vs ".join(f"{o['name']}@{o['depth']:.1f}m" for o in q["objects"].values())
        print(f"  q{q['id']:3d} {kind:6s} {scene:28s} {names}")
    print(f"{len(questions)} questions from {tried} frames tried "
          f"({len({q['scene'] for q in questions})} scenes)")
    del finder
    torch.cuda.empty_cache()
    return questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", choices=["raw", "seaerra"], default="raw", help="what the VLM sees")
    ap.add_argument("--n-binary", type=int, default=50)
    ap.add_argument("--n-metric", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--questions-only", action="store_true", help="build questions + debug images, skip the VLM")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out or f"results/objects_{args.images}_seed{args.seed}")
    for sub in ("marked", "debug"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    questions = build_questions(args, rng, out)
    with open(out / "questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    if args.questions_only:
        return

    model, processor = fe.load_model()
    with open(out / "results.jsonl", "w") as f:
        for q in questions:
            img = draw_boxes(Image.open(q["image"]).convert("RGB"), q["objects"])
            img.save(out / "marked" / f"{q['id']:03d}_{q['kind']}.jpg", quality=90)
            q["response"] = fe.ask(model, processor, img, q["prompt"], max_new_tokens=512)
            q["think"] = fe.extract_tag(q["response"], "think")
            q["answer_text"] = fe.extract_tag(q["response"], "answer")
            q["pred"] = (fe.parse_letter if q["kind"] == "binary" else fe.parse_meters)(q["answer_text"])
            f.write(json.dumps(q) + "\n")
            gt = q["answer"] if q["kind"] == "binary" else round(q["answer"], 2)
            print(f"[{q['id']:3d}] {q['kind']:6s} gt={gt!s:6s} pred={q['pred']!s:6s} | {q['answer_text']!r}")

    fe.summarize(questions, out)


if __name__ == "__main__":
    main()
