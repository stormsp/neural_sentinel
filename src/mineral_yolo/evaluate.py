from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import resolve_path


def _safe_metric(obj: Any, attr: str) -> float | None:
    value = getattr(obj, attr, None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def run_evaluation(
    config: dict[str, Any],
    split: str = "test",
    weights: str | None = None,
    save_predictions: bool = True,
    conf: float | None = None,
    imgsz: int | None = None,
    augment: bool = False,
) -> dict[str, Any]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None

    dataset_yaml = output_dir / "dataset.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {dataset_yaml}")

    weights_path = Path(weights) if weights else output_dir / "runs" / "train" / "weights" / "best.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    image_dir = output_dir / "tiles" / "images" / split
    if not image_dir.exists():
        raise FileNotFoundError(f"Image split directory not found: {image_dir}")

    train_cfg = config["training"]
    infer_cfg = config["inference"]

    model = YOLO(str(weights_path))

    eval_name = f"eval_{split}"
    use_augment = bool(augment or infer_cfg.get("augment", False))
    metrics = model.val(
        data=str(dataset_yaml),
        split=split,
        imgsz=int(imgsz or train_cfg.get("imgsz", 640)),
        batch=int(train_cfg.get("batch", 8)),
        device=train_cfg.get("device", "cpu"),
        augment=use_augment,
        project=str(output_dir / "runs"),
        name=eval_name,
    )

    evaluation_dir = Path(getattr(metrics, "save_dir", output_dir / "runs" / eval_name))

    prediction_dir = None
    prediction_count = 0
    if save_predictions:
        pred_name = f"predict_{split}"
        results = model.predict(
            source=str(image_dir),
            conf=float(conf if conf is not None else infer_cfg.get("conf", 0.25)),
            iou=float(infer_cfg.get("iou", 0.45)),
            imgsz=int(imgsz or train_cfg.get("imgsz", 640)),
            device=train_cfg.get("device", "cpu"),
            augment=use_augment,
            save=True,
            save_txt=bool(infer_cfg.get("save_txt", True)),
            save_conf=bool(infer_cfg.get("save_conf", True)),
            project=str(output_dir / "runs"),
            name=pred_name,
        )
        if results:
            prediction_dir = Path(getattr(results[0], "save_dir", output_dir / "runs" / pred_name))
        else:
            prediction_dir = output_dir / "runs" / pred_name
        prediction_count = len(results)

    box_metrics = getattr(metrics, "box", None)
    return {
        "split": split,
        "weights": str(weights_path),
        "dataset_yaml": str(dataset_yaml),
        "images": str(image_dir),
        "evaluation_dir": str(evaluation_dir),
        "prediction_dir": str(prediction_dir) if prediction_dir else None,
        "prediction_images": prediction_count,
        "conf": float(conf if conf is not None else infer_cfg.get("conf", 0.25)),
        "imgsz": int(imgsz or train_cfg.get("imgsz", 640)),
        "augment": use_augment,
        "metrics": {
            "precision": _safe_metric(box_metrics, "mp") if box_metrics else None,
            "recall": _safe_metric(box_metrics, "mr") if box_metrics else None,
            "map50": _safe_metric(box_metrics, "map50") if box_metrics else None,
            "map50_95": _safe_metric(box_metrics, "map") if box_metrics else None,
        },
    }
