"""
Evaluate a trained YOLOv8 text detection model on ICDAR 2015 test set.

Usage:
  python evaluate.py [--weights runs/text_det/weights/best.pt] [--visualize 10]
"""

import argparse
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


def benchmark_speed(model, img_path: str, device: str, n_runs: int = 100):
    img = cv2.imread(img_path)
    # Warm-up
    for _ in range(5):
        model.predict(img, device=device, verbose=False)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model.predict(img, device=device, verbose=False)
    elapsed = time.perf_counter() - t0
    lat_ms = elapsed / n_runs * 1000
    fps = n_runs / elapsed
    return lat_ms, fps


def draw_boxes(img: np.ndarray, boxes, conf_thresh: float = 0.25) -> np.ndarray:
    out = img.copy()
    for box in boxes:
        conf = float(box.conf)
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out, f"{conf:.2f}", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/text_det/weights/best.pt")
    parser.add_argument("--data", default="configs/icdar2015.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--visualize", type=int, default=10,
                        help="Number of test images to visualize")
    parser.add_argument("--out_dir", default="runs/eval_results")
    args = parser.parse_args()

    import torch
    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    model = YOLO(args.weights)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- mAP evaluation ---
    print("Running validation...")
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        device=device,
        conf=args.conf,
        iou=args.iou,
        project=str(out_dir),
        name="metrics",
        save_json=True,
    )

    print("\n=== Evaluation Results ===")
    print(f"  mAP@0.50      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.50:0.95 : {metrics.box.map:.4f}")
    print(f"  Precision     : {metrics.box.mp:.4f}")
    print(f"  Recall        : {metrics.box.mr:.4f}")

    # --- Visualization ---
    test_img_dir = Path("data/icdar2015/images/test")
    if test_img_dir.exists() and args.visualize > 0:
        imgs = sorted(test_img_dir.glob("*.jpg"))[:args.visualize]
        vis_dir = out_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        for img_path in imgs:
            results = model.predict(str(img_path), conf=args.conf,
                                    device=args.device, verbose=False)
            img = cv2.imread(str(img_path))
            img_vis = draw_boxes(img, results[0].boxes)
            out_path = vis_dir / img_path.name
            cv2.imwrite(str(out_path), img_vis)
        print(f"\nVisualizations saved to {vis_dir}")

    # --- Speed benchmark (GPU) ---
    sample_imgs = list(test_img_dir.glob("*.jpg")) if test_img_dir.exists() else []
    if sample_imgs:
        print("\nBenchmarking inference speed on current device...")
        lat, fps = benchmark_speed(model, str(sample_imgs[0]), device)
        print(f"  Latency : {lat:.2f} ms/image")
        print(f"  FPS     : {fps:.1f}")

        # Save summary
        summary = (
            f"mAP@0.50: {metrics.box.map50:.4f}\n"
            f"mAP@0.50:0.95: {metrics.box.map:.4f}\n"
            f"Precision: {metrics.box.mp:.4f}\n"
            f"Recall: {metrics.box.mr:.4f}\n"
            f"Latency (ms): {lat:.2f}\n"
            f"FPS: {fps:.1f}\n"
        )
        (out_dir / "summary.txt").write_text(summary)
        print(f"\nSummary saved to {out_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
