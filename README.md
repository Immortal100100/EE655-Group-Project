# Scene Text Detection — YOLOv8 (EE655 Course Project)

Detect text in natural scene images using YOLOv8x trained on ICDAR 2015.

## Project Structure

```
.
├── configs/
│   └── icdar2015.yaml      # Dataset config for YOLOv8
├── data/
│   └── prepare_dataset.py  # ICDAR 2015 → YOLO format converter
├── train.py                # Training script
├── evaluate.py             # mAP evaluation + speed benchmark
├── inference.py            # Single image / directory inference
├── app.py                  # Streamlit demo
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Step 1 — Download Data

### ICDAR 2015
1. Register at https://rrc.cvc.uab.es/?ch=4&com=downloads
2. Download:
   - `ch4_training_images.zip`
   - `ch4_training_localization_transcription_gt.zip`
   - `ch4_test_images.zip`
3. Extract to a folder, e.g. `~/datasets/icdar2015/`

### (Optional) SynthText Pretrain
Download from https://www.robots.ox.ac.uk/~vgg/data/scenetext/ and place
pretrained YOLOv8x weights at `weights/yolov8x_synthtext.pt`.

## Step 2 — Prepare Dataset

```bash
python data/prepare_dataset.py --icdar_root ~/datasets/icdar2015 --out_root ./data/icdar2015
```

This converts quad annotations to YOLO bounding boxes and splits 10% of
training data as validation.

## Step 3 — Train

```bash
# From COCO pretrained weights (~4 hours on RTX 3060)
python train.py --epochs 100 --batch 16

# From SynthText pretrained weights (recommended)
python train.py --epochs 100 --batch 16 --pretrain synthtext

# Resume interrupted run
python train.py --resume
```

Checkpoints saved to `runs/text_det/weights/`.

## Step 4 — Evaluate

```bash
python evaluate.py --weights runs/text_det/weights/best.pt --visualize 10
```

Reports mAP@0.50, mAP@0.50:0.95, precision, recall, latency, and FPS.
Results saved to `runs/eval_results/`.

## Step 5 — Inference

```bash
# Single image
python inference.py --source path/to/image.jpg

# Directory
python inference.py --source path/to/images/ --out_dir runs/inference
```

## Step 6 — Streamlit Demo

```bash
streamlit run app.py
```

Open http://localhost:8501, upload an image, and see detected text regions.

## Key Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Model | YOLOv8x | Best accuracy/speed tradeoff |
| Input size | 640×640 | Standard YOLOv8 default |
| Batch size | 16 | Fits RTX 3060 12GB |
| Epochs | 100 | With patience=20 early stopping |
| Optimizer | AdamW | lr=1e-3, decay=5e-4 |
| Augmentation | Mosaic, MixUp, flips, HSV | Improves robustness |

## Notes

- Illegible instances (transcription `###`) are excluded during conversion.
- The model predicts axis-aligned bounding boxes; ICDAR uses rotated quads,
  so mAP is a lower bound vs. the official ICDAR evaluation protocol.
- For Jetson Nano benchmarks, copy `runs/text_det/weights/best.pt` to the
  device and run `evaluate.py --device cpu` (or export to TensorRT first).
