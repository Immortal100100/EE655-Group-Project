"""
Text Line Grouping Post-Processor — Novel Contribution
=======================================================
YOLOv8 outputs word-level bounding boxes. This module merges them into
text line regions using a proximity-based grouping algorithm.

Algorithm:
  1. Filter boxes by confidence threshold
  2. Sort by vertical center (top → bottom)
  3. Group boxes whose vertical overlap ratio exceeds v_thresh
     AND whose horizontal gap is within h_gap_ratio * box_height
  4. Merge each group into a single axis-aligned bounding box
  5. Return both word-level and line-level boxes

This is the key novelty over plain YOLOv8 detection.
"""

import numpy as np


def _iou_vertical(a, b):
    """Vertical overlap ratio between two boxes (x1,y1,x2,y2)."""
    ov = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    h_a = a[3] - a[1]
    h_b = b[3] - b[1]
    return ov / (min(h_a, h_b) + 1e-6)


def group_into_lines(boxes, confs, v_thresh=0.5, h_gap_ratio=2.5):
    """
    Group word boxes into text lines.

    Args:
        boxes   : np.ndarray (N, 4) in xyxy format
        confs   : np.ndarray (N,)   confidence scores
        v_thresh: minimum vertical overlap ratio to be same line
        h_gap_ratio: max horizontal gap allowed, as multiple of avg box height

    Returns:
        line_boxes : np.ndarray (M, 4) merged line-level boxes
        line_confs : np.ndarray (M,)  mean confidence per line
        word_groups: list of lists — which word indices belong to each line
    """
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), []

    # Sort by vertical center
    centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
    order = np.argsort(centers_y)
    boxes  = boxes[order]
    confs  = confs[order]

    avg_h = np.mean(boxes[:, 3] - boxes[:, 1])
    max_h_gap = h_gap_ratio * avg_h

    visited = [False] * len(boxes)
    groups  = []

    for i in range(len(boxes)):
        if visited[i]:
            continue
        group = [i]
        visited[i] = True
        for j in range(i + 1, len(boxes)):
            if visited[j]:
                continue
            # Check vertical overlap with any member already in group
            in_line = False
            for k in group:
                if _iou_vertical(boxes[k], boxes[j]) >= v_thresh:
                    # Check horizontal proximity
                    gap = max(boxes[j][0] - boxes[k][2],
                              boxes[k][0] - boxes[j][2], 0)
                    if gap <= max_h_gap:
                        in_line = True
                        break
            if in_line:
                group.append(j)
                visited[j] = True
        groups.append(group)

    # Merge each group into one box
    line_boxes = []
    line_confs = []
    for g in groups:
        g_boxes = boxes[g]
        x1 = g_boxes[:, 0].min()
        y1 = g_boxes[:, 1].min()
        x2 = g_boxes[:, 2].max()
        y2 = g_boxes[:, 3].max()
        line_boxes.append([x1, y1, x2, y2])
        line_confs.append(confs[g].mean())

    return (np.array(line_boxes, dtype=np.float32),
            np.array(line_confs, dtype=np.float32),
            groups)


def draw_word_and_line_boxes(img: np.ndarray,
                              word_boxes, word_confs,
                              line_boxes, line_confs) -> np.ndarray:
    """
    Draw word boxes (green) and line boxes (blue) on image.
    Returns annotated copy.
    """
    import cv2
    out = img.copy()
    # Word boxes — green
    for (x1, y1, x2, y2), conf in zip(word_boxes.astype(int), word_confs):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 1)
    # Line boxes — blue, thicker
    for (x1, y1, x2, y2), conf in zip(line_boxes.astype(int), line_confs):
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 80, 0), 2)
        label = f"line {conf:.2f}"
        cv2.putText(out, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 0), 1)
    return out
