"""Scene-level train/val/test split of FLSea -> splits/{train,val,test}.csv

Whole scenes go to one split: frames are 10 fps video, so a frame-level split would leak
near-duplicate frames between train and test.

Paths are relative to /mnt/workspace/datasets (they start at FLSea/): use DATASETS / row["raw_path"].
Frames are subsampled in time: within each scene, keep a frame only if it is at least --min-gap seconds
after the previously kept one (default 1 s, i.e. ~1 fps instead of 10 fps). Only frames that have all
three files (raw, seaErra, depth) are used.  --min-gap 0 keeps every such frame.

    python scripts/dataset/make_splits.py               # ~1 fps
    python scripts/dataset/make_splits.py --min-gap 2   # sparser
"""
import argparse
import csv
from pathlib import Path

DATASETS = Path("/mnt/workspace/datasets")         # paths in the CSVs are relative to this, e.g. FLSea/FLSea_VI/...
ROOT = DATASETS / "FLSea/FLSea_VI/archive"
OUT = Path(__file__).resolve().parents[2] / "splits"

SPLITS = {
    "train": ["canyons/flatiron", "canyons/u_canyon", "red_sea/big_dice_loop", "red_sea/cross_pyramid_loop",
              "red_sea/dice_path", "red_sea/northeast_path", "red_sea/pier_path"],
    "val": ["canyons/tiny_canyon", "red_sea/coral_table_loop", "red_sea/landward_path"],
    "test": ["canyons/horse_canyon", "red_sea/sub_pier"],
}
COLUMNS = ["split", "region", "scene", "timestamp", "raw_path", "seaerra_path", "depth_path"]


def rows(split, scene, min_gap):
    d = ROOT / scene
    last = None
    for dp in sorted((d / "depth").glob("*_SeaErra_abs_depth.tif")):
        ts = dp.name.split("_")[0]
        raw, sea = d / "imgs" / f"{ts}.tiff", d / "seaErra" / f"{ts}_SeaErra.tiff"
        if not (raw.exists() and sea.exists()):
            continue
        t = int(ts) / 1e7  # timestamps are seconds * 1e7
        if last is not None and t - last < min_gap:
            continue
        last = t
        rel = lambda p: str(p.relative_to(DATASETS))
        yield {"split": split, "region": scene.split("/")[0], "scene": scene.split("/")[1], "timestamp": ts,
               "raw_path": rel(raw), "seaerra_path": rel(sea), "depth_path": rel(dp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-gap", type=float, default=1.0, help="min seconds between kept frames in a scene")
    args = ap.parse_args()
    all_scenes = sorted(str(p.relative_to(ROOT)) for p in ROOT.glob("*/*") if (p / "depth").is_dir())
    assigned = [s for v in SPLITS.values() for s in v]
    assert sorted(assigned) == all_scenes, f"split must cover every scene exactly once: {all_scenes}"

    OUT.mkdir(exist_ok=True)
    for split, scenes in SPLITS.items():
        data = [r for s in scenes for r in rows(split, s, args.min_gap)]
        with open(OUT / f"{split}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(data)
        per_scene = {s.split("/")[1]: sum(r["scene"] == s.split("/")[1] for r in data) for s in scenes}
        print(f"{split:5s}: {len(data):5d} frames  {per_scene}")


if __name__ == "__main__":
    main()
