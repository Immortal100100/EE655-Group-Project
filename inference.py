"""
Run inference on a single image or directory.

Usage:
  python inference.py --source image.jpg
  python inference.py --source ./test_images/ --out_dir ./detections
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from postprocess import group_into_lines, draw_word_and_line_boxes


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def apply_nms_and_draw(img: np.ndarray, boxes, conf_thresh: float,
                       line_merge_gap: int = 5) -> np.ndarray:
    """Draw boxes; optionally merge nearby boxes into text lines."""
    out = img.copy()
    kept = []
    for box in boxes:
        conf = float(box.conf)
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        kept.append((x1, y1, x2, y2, conf))

    for (x1, y1, x2, y2, conf) in kept:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        label = f"{conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 2, y1), (0, 200, 0), -1)
        cv2.putText(out, label, (x1 + 1, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return out


def predict_image(model, img_path: str, conf: float, device: str) -> np.ndarray:
    results = model.predict(img_path, conf=conf, device=device, verbose=False)
    img = cv2.imread(img_path)
    boxes = results[0].boxes
    # Word-level boxes
    word_boxes, word_confs = [], []
    for box in boxes:
        if float(box.conf) >= conf:
            word_boxes.append(box.xyxy[0].cpu().numpy())
            word_confs.append(float(box.conf))
    if word_boxes:
        word_boxes = np.array(word_boxes)
        word_confs = np.array(word_confs)
        # Text line grouping — novel post-processing
        line_boxes, line_confs, _ = group_into_lines(word_boxes, word_confs)
        return draw_word_and_line_boxes(img, word_boxes, word_confs,
                                        line_boxes, line_confs)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/text_det/weights/best.pt")
    parser.add_argument("--source", required=True,
                        help="Image file or directory")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out_dir", default="runs/inference")
    args = parser.parse_args()

    import torch
    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    model = YOLO(args.weights)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = Path(args.source)
    if source.is_dir():
        paths = [p for p in source.iterdir() if p.suffix.lower() in SUPPORTED_EXTS]
    else:
        paths = [source]

    print(f"Running inference on {len(paths)} image(s)...")
    for p in paths:
        vis = predict_image(model, str(p), args.conf, device)
        out_path = out_dir / p.name
        cv2.imwrite(str(out_path), vis)
        print(f"  Saved: {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
