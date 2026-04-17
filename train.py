"""
Train / fine-tune YOLOv8 for scene text detection on ICDAR 2015.

Recommended training strategy (course project):
  Stage 1 — Quick baseline (done):
    python train.py --model yolov8m --epochs 40 --imgsz 512

  Stage 2 — Fine-tune baseline at full resolution:
    python train.py --resume --epochs 80 --imgsz 640 --lr0 1e-4

  Stage 3 — Full YOLOv8x for best accuracy:
    python train.py --model yolov8x --epochs 100 --imgsz 640 --name text_det_x
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def get_weights(model: str, resume: bool, name: str) -> str:
    if resume:
        ckpt = Path(f"runs/detect/{name}/weights/last.pt")
        if not ckpt.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt}")
        return str(ckpt)
    return f"{model}.pt"  # auto-downloaded from ultralytics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8m",
                        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
                        help="Model variant to train")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=1e-3,
                        help="Initial LR (use 1e-4 for fine-tuning)")
    parser.add_argument("--name", default="text_det",
                        help="Run name under runs/detect/")
    parser.add_argument("--pretrain", choices=["none", "synthtext"], default="none")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from runs/detect/<name>/weights/last.pt")
    parser.add_argument("--device", default=None,
                        help="CUDA device index or 'cpu' (auto-detected)")
    args = parser.parse_args()

    import torch
    device = args.device if args.device is not None else (
        "0" if torch.cuda.is_available() else "cpu"
    )

    weights = get_weights(args.model, args.resume, args.name)
    model = YOLO(weights)

    print(f"Training on device: {device}  |  model: {args.model}  |  "
          f"imgsz: {args.imgsz}  |  epochs: {args.epochs}")

    model.train(
        data="configs/icdar2015.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project="runs/detect",
        name=args.name,
        exist_ok=args.resume,
        resume=args.resume,
        # Augmentation
        mosaic=1.0,
        mixup=0.15,
        degrees=10,
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        copy_paste=0.1,       # extra augmentation for small datasets
        # Optimizer
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        weight_decay=5e-4,
        warmup_epochs=3,
        amp=True,
        # Logging
        plots=True,
        save=True,
        save_period=10,
        val=True,
        patience=20,
        workers=0,
    )


if __name__ == "__main__":
    main()
