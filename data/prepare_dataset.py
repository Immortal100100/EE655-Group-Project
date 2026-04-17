"""
Converts ICDAR 2015 annotations to YOLO format.

ICDAR 2015 gt format per line:
  x1,y1,x2,y2,x3,y3,x4,y4,transcription

YOLO format per line:
  class cx cy w h  (normalized 0-1)

Usage:
  python data/prepare_dataset.py --icdar_root <path_to_icdar2015> --out_root ./data/icdar2015
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def quad_to_bbox(pts):
    """Convert 4-point quad to axis-aligned bounding box."""
    xs = pts[0::2]
    ys = pts[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def convert_split(img_dir: Path, gt_dir: Path, out_img_dir: Path, out_lbl_dir: Path):
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    gt_files = sorted(gt_dir.glob("gt_*.txt"))
    skipped = 0

    for gt_file in tqdm(gt_files, desc=f"Converting {gt_dir.name}"):
        img_stem = gt_file.stem.replace("gt_", "")
        img_path = None
        for ext in (".jpg", ".png", ".jpeg"):
            candidate = img_dir / f"{img_stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            skipped += 1
            continue

        with Image.open(img_path) as img:
            W, H = img.size

        lines = []
        with open(gt_file, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 9:
                    continue
                try:
                    coords = list(map(float, parts[:8]))
                except ValueError:
                    continue
                transcription = ",".join(parts[8:]).strip()
                if transcription == "###":  # illegible — skip
                    continue

                x1, y1, x2, y2 = quad_to_bbox(coords)
                cx = ((x1 + x2) / 2) / W
                cy = ((y1 + y2) / 2) / H
                w = (x2 - x1) / W
                h = (y2 - y1) / H
                cx, cy, w, h = (
                    np.clip(cx, 0, 1),
                    np.clip(cy, 0, 1),
                    np.clip(w, 0, 1),
                    np.clip(h, 0, 1),
                )
                lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        if not lines:
            skipped += 1
            continue

        shutil.copy(img_path, out_img_dir / img_path.name)
        lbl_out = out_lbl_dir / f"{img_stem}.txt"
        lbl_out.write_text("\n".join(lines))

    print(f"  Done. Skipped: {skipped}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--icdar_root", required=True,
                        help="Root of downloaded ICDAR 2015 dataset")
    parser.add_argument("--out_root", default="./data/icdar2015",
                        help="Output root for YOLO-formatted dataset")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Fraction of train set to use as validation")
    args = parser.parse_args()

    icdar = Path(args.icdar_root)
    out = Path(args.out_root)

    # --- Training split (with optional val holdout) ---
    train_imgs = icdar / "ch4_training_images"
    train_gts = icdar / "ch4_training_localization_transcription_gt"

    all_gt = sorted(train_gts.glob("gt_*.txt"))
    n_val = max(1, int(len(all_gt) * args.val_split))
    val_gts = all_gt[:n_val]
    train_gts_list = all_gt[n_val:]

    # Write temp gt dirs
    import tempfile, random
    tmp_train = Path(tempfile.mkdtemp())
    tmp_val = Path(tempfile.mkdtemp())
    for f in train_gts_list:
        shutil.copy(f, tmp_train / f.name)
    for f in val_gts:
        shutil.copy(f, tmp_val / f.name)

    print("Converting train split...")
    convert_split(train_imgs, tmp_train, out / "images/train", out / "labels/train")

    print("Converting val split...")
    convert_split(train_imgs, tmp_val, out / "images/val", out / "labels/val")

    # --- Test split (no labels) ---
    test_imgs = icdar / "ch4_test_images"
    test_out = out / "images/test"
    test_out.mkdir(parents=True, exist_ok=True)
    for img in test_imgs.glob("*"):
        shutil.copy(img, test_out / img.name)
    print(f"Copied test images to {test_out}")

    shutil.rmtree(tmp_train)
    shutil.rmtree(tmp_val)
    print("Dataset preparation complete.")


if __name__ == "__main__":
    main()
