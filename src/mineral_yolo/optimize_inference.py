from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from ultralytics import YOLO

from .config import resolve_path


def _load_ground_truth_boxes(label_path: Path, image_path: Path) -> list[list[float]]:
    if not label_path.exists():
        return []

    with Image.open(image_path) as image:
        width, height = image.size

    boxes: list[list[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        _, x_center, y_center, box_width, box_height = map(float, parts)
        x1 = (x_center - box_width / 2.0) * width
        y1 = (y_center - box_height / 2.0) * height
        x2 = (x_center + box_width / 2.0) * width
        y2 = (y_center + box_height / 2.0) * height
        boxes.append([x1, y1, x2, y2])

    return boxes


def _box_iou(box_a: list[float], box_b: list[float]) -> float:
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    inter_width = max(0.0, x_right - x_left)
    inter_height = max(0.0, y_bottom - y_top)
    inter_area = inter_width * inter_height
    if inter_area <= 0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0

    return inter_area / union


def _evaluate_threshold(
    predictions: dict[str, list[dict[str, float | list[float]]]],
    labels_dir: Path,
    images_dir: Path,
    threshold: float,
    iou_match: float,
) -> dict[str, float]:
    tp = 0
    fp = 0
    fn = 0

    for image_path in sorted(images_dir.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            continue

        gt_boxes = _load_ground_truth_boxes(labels_dir / f"{image_path.stem}.txt", image_path)
        pred_boxes = [
            pred["xyxy"]
            for pred in predictions.get(image_path.name, [])
            if float(pred["conf"]) >= threshold
        ]

        matched_gt: set[int] = set()
        for pred_box in pred_boxes:
            best_iou = 0.0
            best_idx = None
            for idx, gt_box in enumerate(gt_boxes):
                if idx in matched_gt:
                    continue
                iou = _box_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx is not None and best_iou >= iou_match:
                matched_gt.add(best_idx)
                tp += 1
            else:
                fp += 1

        fn += max(0, len(gt_boxes) - len(matched_gt))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "threshold": threshold,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def optimize_inference_threshold(
    config: dict[str, Any],
    split: str = "val",
    weights: str | None = None,
    iou_match: float = 0.5,
    min_conf: float = 0.001,
    threshold_step: float = 0.025,
    augment: bool = False,
    imgsz: int | None = None,
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None

    dataset_yaml = output_dir / "dataset.yaml"
    images_dir = output_dir / "tiles" / "images" / split
    labels_dir = output_dir / "tiles" / "labels" / split
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {dataset_yaml}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Image split directory not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Label split directory not found: {labels_dir}")

    train_cfg = config["training"]
    infer_cfg = config["inference"]
    weights_path = Path(weights) if weights else output_dir / "runs" / "train" / "weights" / "best.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(images_dir),
        conf=min_conf,
        iou=float(infer_cfg.get("iou", 0.45)),
        imgsz=int(imgsz or train_cfg.get("imgsz", 640)),
        device=train_cfg.get("device", "cpu"),
        augment=augment,
        save=False,
        verbose=False,
        stream=False,
    )

    predictions: dict[str, list[dict[str, float | list[float]]]] = {}
    for result in results:
        boxes = result.boxes
        image_name = Path(result.path).name
        predictions[image_name] = []
        if boxes is None:
            continue
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        for coords, conf in zip(xyxy, confs):
            predictions[image_name].append({"xyxy": coords.tolist(), "conf": float(conf)})

    if fixed_threshold is not None:
        rows = [
            _evaluate_threshold(
                predictions,
                labels_dir=labels_dir,
                images_dir=images_dir,
                threshold=float(fixed_threshold),
                iou_match=iou_match,
            )
        ]
        best = rows[0]
    else:
        thresholds = np.arange(min_conf, 1.0 + threshold_step, threshold_step)
        rows = [
            _evaluate_threshold(predictions, labels_dir=labels_dir, images_dir=images_dir, threshold=float(th), iou_match=iou_match)
            for th in thresholds
        ]
        rows = sorted(rows, key=lambda row: (row["f1"], row["recall"], row["precision"]), reverse=True)
        best = rows[0]

    optimization_dir = output_dir / "runs" / f"optimize_{split}"
    optimization_dir.mkdir(parents=True, exist_ok=True)
    summary_path = optimization_dir / "threshold_summary.json"
    summary = {
        "split": split,
        "weights": str(weights_path),
        "imgsz": int(imgsz or train_cfg.get("imgsz", 640)),
        "augment": augment,
        "iou_match": iou_match,
        "min_conf": min_conf,
        "threshold_step": threshold_step,
        "fixed_threshold": fixed_threshold,
        "best": best,
        "top5": rows[:5],
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
