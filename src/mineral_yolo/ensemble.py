from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from .config import resolve_path
from .metrics import evaluate_yolo_predictions, save_metrics_summary

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _merge_boxes(boxes: list[np.ndarray], confs: list[float], iou_threshold: float) -> list[dict[str, Any]]:
    order = sorted(range(len(boxes)), key=lambda idx: confs[idx], reverse=True)
    merged: list[dict[str, Any]] = []

    while order:
        current_idx = order.pop(0)
        cluster = [current_idx]
        remaining = []
        for idx in order:
            if _iou_xyxy(boxes[current_idx], boxes[idx]) >= iou_threshold:
                cluster.append(idx)
            else:
                remaining.append(idx)
        order = remaining

        weights = np.array([confs[idx] for idx in cluster], dtype=np.float32)
        coords = np.stack([boxes[idx] for idx in cluster], axis=0).astype(np.float32)
        weighted_box = (coords * weights[:, None]).sum(axis=0) / weights.sum()
        merged.append(
            {
                "xyxy": weighted_box.tolist(),
                "conf": float(max(confs[idx] for idx in cluster)),
                "votes": len(cluster),
            }
        )

    return merged


def _read_prediction_labels(label_path: Path) -> list[dict[str, Any]]:
    if not label_path.exists():
        return []
    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    items: list[dict[str, Any]] = []
    for line in content.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        xc = float(parts[1])
        yc = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])
        conf = float(parts[5]) if len(parts) >= 6 else 1.0
        x1 = xc - (w / 2.0)
        y1 = yc - (h / 2.0)
        x2 = xc + (w / 2.0)
        y2 = yc + (h / 2.0)
        items.append({"xyxy": [x1, y1, x2, y2], "conf": conf})
    return items


def run_prediction_directory_ensemble(
    image_dir: str | Path,
    prediction_dirs: list[str | Path],
    output_dir: str | Path,
    ensemble_iou: float = 0.5,
    min_votes: int = 1,
    confidence_threshold: float = 0.0,
) -> dict[str, Any]:
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_image_dir = output_dir / "images"
    output_label_dir = output_dir / "labels"
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    resolved_prediction_dirs = [Path(path) for path in prediction_dirs]
    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)

    saved_images = 0
    for image_path in image_paths:
        boxes: list[np.ndarray] = []
        confs: list[float] = []
        for pred_dir in resolved_prediction_dirs:
            for pred in _read_prediction_labels(pred_dir / f"{image_path.stem}.txt"):
                boxes.append(np.array(pred["xyxy"], dtype=np.float32))
                confs.append(float(pred["conf"]))

        merged = _merge_boxes(boxes, confs, iou_threshold=ensemble_iou) if boxes else []
        merged = [pred for pred in merged if pred["votes"] >= min_votes and float(pred["conf"]) >= confidence_threshold]

        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        lines = []
        for pred in merged:
            x1n, y1n, x2n, y2n = pred["xyxy"]
            x1 = x1n * w
            y1 = y1n * h
            x2 = x2n * w
            y2 = y2n * h
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 200, 0), 2)
            cv2.putText(
                image,
                f"{pred['conf']:.2f} ({pred['votes']})",
                (int(x1), max(0, int(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                1,
                cv2.LINE_AA,
            )
            xc = (x1n + x2n) / 2.0
            yc = (y1n + y2n) / 2.0
            bw = x2n - x1n
            bh = y2n - y1n
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {pred['conf']:.6f}")

        cv2.imwrite(str(output_image_dir / image_path.name), image)
        (output_label_dir / f"{image_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        saved_images += 1

    summary = {
        "image_dir": str(image_dir),
        "prediction_dirs": [str(path) for path in resolved_prediction_dirs],
        "prediction_dir": str(output_dir),
        "images_processed": saved_images,
        "ensemble_iou": ensemble_iou,
        "min_votes": min_votes,
        "confidence_threshold": confidence_threshold,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_ensemble_prediction(
    config: dict[str, Any],
    weights: list[str],
    source: str | None = None,
    conf: float | None = None,
    imgsz: int | None = None,
    augment: bool = False,
    ensemble_iou: float = 0.5,
    min_votes: int = 1,
    output_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    if len(weights) < 2:
        raise ValueError("Ensemble mode expects at least two weight files.")

    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None

    train_cfg = config["training"]
    infer_cfg = config["inference"]
    source_path = Path(source) if source else output_dir / "tiles" / "images" / "val"
    use_conf = float(conf if conf is not None else infer_cfg.get("conf", 0.25))
    use_imgsz = int(imgsz or train_cfg.get("imgsz", 640))
    use_augment = bool(augment or infer_cfg.get("augment", False))

    per_model_predictions: list[dict[str, list[dict[str, Any]]]] = []
    image_paths = sorted(path for path in source_path.glob("*.png"))

    for weight_path in weights:
        model = YOLO(str(weight_path))
        results = model.predict(
            source=str(source_path),
            conf=use_conf,
            iou=float(infer_cfg.get("iou", 0.45)),
            imgsz=use_imgsz,
            device=train_cfg.get("device", "cpu"),
            augment=use_augment,
            save=False,
            verbose=False,
        )
        predictions: dict[str, list[dict[str, Any]]] = {}
        for result in results:
            image_name = Path(result.path).name
            predictions[image_name] = []
            boxes = result.boxes
            if boxes is None:
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            for coords, score in zip(xyxy, confs):
                predictions[image_name].append({"xyxy": coords.tolist(), "conf": float(score)})
        per_model_predictions.append(predictions)

    ensemble_dir = Path(output_dir_override) if output_dir_override is not None else (output_dir / "runs" / "ensemble_predict")
    image_dir = ensemble_dir / "images"
    label_dir = ensemble_dir / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    saved_images = 0
    for image_path in image_paths:
        boxes: list[np.ndarray] = []
        confs: list[float] = []
        for predictions in per_model_predictions:
            for pred in predictions.get(image_path.name, []):
                boxes.append(np.array(pred["xyxy"], dtype=np.float32))
                confs.append(float(pred["conf"]))

        merged = _merge_boxes(boxes, confs, iou_threshold=ensemble_iou) if boxes else []
        merged = [pred for pred in merged if pred["votes"] >= min_votes]

        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        lines = []
        for pred in merged:
            x1, y1, x2, y2 = pred["xyxy"]
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            cv2.putText(
                image,
                f"{pred['conf']:.2f} ({pred['votes']})",
                (int(x1), max(0, int(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            xc = ((x1 + x2) / 2.0) / w
            yc = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {pred['conf']:.6f}")

        cv2.imwrite(str(image_dir / image_path.name), image)
        (label_dir / f"{image_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        saved_images += 1

    summary = {
        "source": str(source_path),
        "weights": weights,
        "prediction_dir": str(ensemble_dir),
        "images_processed": saved_images,
        "conf": use_conf,
        "imgsz": use_imgsz,
        "augment": use_augment,
        "ensemble_iou": ensemble_iou,
        "min_votes": min_votes,
    }
    (ensemble_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def evaluate_ensemble_prediction(
    config: dict[str, Any],
    split: str = "test",
    weights: list[str] | None = None,
    source: str | None = None,
    conf: float | None = None,
    imgsz: int | None = None,
    augment: bool = False,
    ensemble_iou: float = 0.5,
    min_votes: int = 1,
    iou_match: float = 0.5,
) -> dict[str, Any]:
    if not weights:
        raise ValueError("Ensemble evaluation expects at least two weight files.")

    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    image_dir = Path(source) if source else output_dir / "tiles" / "images" / split
    label_dir = output_dir / "tiles" / "labels" / split
    if not image_dir.exists():
        raise FileNotFoundError(f"Image split directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label split directory not found: {label_dir}")

    predict_summary = run_ensemble_prediction(
        config,
        weights=weights,
        source=str(image_dir),
        conf=conf,
        imgsz=imgsz,
        augment=augment,
        ensemble_iou=ensemble_iou,
        min_votes=min_votes,
    )

    prediction_dir = Path(predict_summary["prediction_dir"]) / "labels"
    metrics = evaluate_yolo_predictions(
        prediction_dir=prediction_dir,
        ground_truth_dir=label_dir,
        iou_threshold=iou_match,
        confidence_threshold=float(conf or 0.0),
    )
    summary = {
        **predict_summary,
        "split": split,
        "label_dir": str(label_dir),
        "metrics": metrics,
    }
    save_metrics_summary(Path(predict_summary["prediction_dir"]) / "metrics_summary.json", summary)
    return summary


def evaluate_prediction_directories(
    config: dict[str, Any],
    prediction_dirs: list[str],
    split: str = "test",
    ensemble_iou: float = 0.5,
    min_votes: int = 1,
    confidence_threshold: float = 0.0,
    iou_match: float = 0.5,
    output_name: str = "ensemble_predict_dirs",
) -> dict[str, Any]:
    if len(prediction_dirs) < 2:
        raise ValueError("Directory ensemble expects at least two prediction directories.")

    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    image_dir = output_dir / "tiles" / "images" / split
    label_dir = output_dir / "tiles" / "labels" / split
    ensemble_dir = output_dir / "runs" / output_name
    predict_summary = run_prediction_directory_ensemble(
        image_dir=image_dir,
        prediction_dirs=prediction_dirs,
        output_dir=ensemble_dir,
        ensemble_iou=ensemble_iou,
        min_votes=min_votes,
        confidence_threshold=confidence_threshold,
    )

    metrics = evaluate_yolo_predictions(
        prediction_dir=ensemble_dir / "labels",
        ground_truth_dir=label_dir,
        iou_threshold=iou_match,
        confidence_threshold=0.0,
    )
    summary = {
        "split": split,
        **predict_summary,
        "metrics": metrics,
    }
    save_metrics_summary(ensemble_dir / "metrics_summary.json", summary)
    return summary
