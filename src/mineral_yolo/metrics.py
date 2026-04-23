from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    xc, yc, w, h = box.tolist()
    half_w = w / 2.0
    half_h = h / 2.0
    return np.array([xc - half_w, yc - half_h, xc + half_w, yc + half_h], dtype=np.float32)


def _iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _read_yolo_file(path: Path, has_confidence: bool) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if not path.exists():
        return entries

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return entries

    for raw_line in content.splitlines():
        parts = raw_line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        coords = np.array([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])], dtype=np.float32)
        record: dict[str, Any] = {
            "class_id": class_id,
            "xyxy": _xywh_to_xyxy(coords),
        }
        if has_confidence and len(parts) >= 6:
            record["conf"] = float(parts[5])
        entries.append(record)
    return entries


def evaluate_yolo_predictions(
    prediction_dir: str | Path,
    ground_truth_dir: str | Path,
    iou_threshold: float = 0.5,
    confidence_threshold: float = 0.0,
) -> dict[str, Any]:
    prediction_dir = Path(prediction_dir)
    ground_truth_dir = Path(ground_truth_dir)

    image_ids = sorted({path.stem for path in ground_truth_dir.glob("*.txt")})
    tp = 0
    fp = 0
    fn = 0
    matched_images = 0

    for image_id in image_ids:
        gt_items = _read_yolo_file(ground_truth_dir / f"{image_id}.txt", has_confidence=False)
        pred_items = [
            item
            for item in _read_yolo_file(prediction_dir / f"{image_id}.txt", has_confidence=True)
            if float(item.get("conf", 0.0)) >= confidence_threshold
        ]
        if gt_items:
            matched_images += 1

        used_gt: set[int] = set()
        pred_items = sorted(pred_items, key=lambda item: float(item.get("conf", 0.0)), reverse=True)

        for pred in pred_items:
            best_idx = None
            best_iou = 0.0
            for gt_idx, gt in enumerate(gt_items):
                if gt_idx in used_gt or int(gt["class_id"]) != int(pred["class_id"]):
                    continue
                iou = _iou_xyxy(pred["xyxy"], gt["xyxy"])
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = gt_idx
            if best_idx is not None:
                used_gt.add(best_idx)
                tp += 1
            else:
                fp += 1

        fn += max(0, len(gt_items) - len(used_gt))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    summary = {
        "images": len(image_ids),
        "images_with_gt": matched_images,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou_threshold": iou_threshold,
        "confidence_threshold": confidence_threshold,
    }
    return summary


def save_metrics_summary(path: str | Path, summary: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
