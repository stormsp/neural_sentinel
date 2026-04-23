from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import resolve_path


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    dataset_yaml = output_dir / "dataset.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {dataset_yaml}")

    train_cfg = config["training"]
    model_path = train_cfg.get("model", "yolov8n.pt")
    resolved_model = resolve_path(config, model_path)
    model = YOLO(str(resolved_model) if resolved_model and resolved_model.exists() else model_path)
    overrides = dict(train_cfg.get("overrides", {}))
    results = model.train(
        data=str(dataset_yaml),
        epochs=int(train_cfg.get("epochs", 100)),
        imgsz=int(train_cfg.get("imgsz", 640)),
        batch=int(train_cfg.get("batch", 8)),
        device=train_cfg.get("device", "cpu"),
        patience=int(train_cfg.get("patience", 20)),
        project=str(output_dir / "runs"),
        name="train",
        **overrides,
    )
    return {
        "save_dir": str(Path(results.save_dir)),
        "best_weights": str(Path(results.save_dir) / "weights" / "best.pt"),
    }
