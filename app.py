"""
Streamlit demo for YOLOv8 text detection.

Usage:
  streamlit run app.py
"""

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from postprocess import group_into_lines, draw_word_and_line_boxes

DEFAULT_WEIGHTS = "runs/detect/runs/text_det/weights/best.pt"


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def detect(model: YOLO, img: np.ndarray, conf: float) -> tuple[np.ndarray, int, int, float]:
    t0 = time.perf_counter()
    results = model.predict(img, conf=conf, verbose=False)
    latency = (time.perf_counter() - t0) * 1000

    boxes = results[0].boxes
    word_boxes, word_confs = [], []
    for box in boxes:
        if float(box.conf) >= conf:
            word_boxes.append(box.xyxy[0].cpu().numpy())
            word_confs.append(float(box.conf))

    if word_boxes:
        word_boxes = np.array(word_boxes)
        word_confs = np.array(word_confs)
        line_boxes, line_confs, _ = group_into_lines(word_boxes, word_confs)
        out = draw_word_and_line_boxes(img, word_boxes, word_confs,
                                       line_boxes, line_confs)
        return out, len(word_boxes), len(line_boxes), latency
    return img.copy(), 0, 0, latency


def main():
    st.set_page_config(page_title="Text Detection Demo", layout="wide")
    st.title("Scene Text Detection — YOLOv8")

    with st.sidebar:
        st.header("Settings")
        weights_path = st.text_input("Model weights", DEFAULT_WEIGHTS)
        conf_thresh = st.slider("Confidence threshold", 0.1, 0.9, 0.25, 0.05)
        st.markdown("---")
        st.caption("EE655 Course Project")

    if not Path(weights_path).exists():
        st.warning(f"Weights not found at `{weights_path}`. Train the model first.")
        st.stop()

    model = load_model(weights_path)
    st.success(f"Model loaded: `{weights_path}`")

    uploaded = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        img_np = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Input")
            st.image(pil_img, use_container_width=True)

        with st.spinner("Running detection + line grouping..."):
            vis, n_words, n_lines, latency = detect(model, img_np, conf_thresh)

        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        with col2:
            st.subheader(f"Detections — {n_words} words / {n_lines} lines")
            st.image(vis_rgb, use_container_width=True)
            st.caption("🟢 Green = word boxes (YOLOv8)  🔵 Blue = text lines (post-processor)")

        c1, c2, c3 = st.columns(3)
        c1.metric("Word regions", n_words)
        c2.metric("Text lines", n_lines)
        c3.metric("Latency", f"{latency:.1f} ms")
        st.metric("FPS", f"{1000/latency:.1f}")

        # Download result
        _, buf = cv2.imencode(".jpg", vis)
        st.download_button(
            "Download result", buf.tobytes(),
            file_name=f"detected_{uploaded.name}",
            mime="image/jpeg",
        )


if __name__ == "__main__":
    main()
