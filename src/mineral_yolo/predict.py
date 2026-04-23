from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import resolve_path


def run_prediction(
    config: dict[str, Any],
    source: str | None = None,
    weights: str | None = None,
    conf: float | None = None,
    imgsz: int | None = None,
    augment: bool = False,
    output_project_dir: str | None = None,
    output_name: str = "predict",
    exist_ok: bool = False,
) -> dict[str, Any]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None

    train_cfg = config["training"]
    infer_cfg = config["inference"]
    source_path = Path(source) if source else output_dir / "tiles" / "images" / "val"
    weights_path = Path(weights) if weights else output_dir / "runs" / "train" / "weights" / "best.pt"

    model = YOLO(str(weights_path))
    use_augment = bool(augment or infer_cfg.get("augment", False))
    results = model.predict(
        source=str(source_path),
        conf=float(conf if conf is not None else infer_cfg.get("conf", 0.25)),
        iou=float(infer_cfg.get("iou", 0.45)),
        imgsz=int(imgsz or train_cfg.get("imgsz", 640)),
        device=train_cfg.get("device", "cpu"),
        augment=use_augment,
        save=True,
        save_txt=bool(infer_cfg.get("save_txt", True)),
        save_conf=bool(infer_cfg.get("save_conf", True)),
        project=str(Path(output_project_dir) if output_project_dir else (output_dir / "runs")),
        name=output_name,
        exist_ok=exist_ok,
    )
    prediction_dir = None
    if results:
        prediction_dir = str(Path(getattr(results[0], "save_dir", output_dir / "runs" / "predict")))
    return {
        "predictions": len(results),
        "source": str(source_path),
        "weights": str(weights_path),
        "prediction_dir": prediction_dir,
        "conf": float(conf if conf is not None else infer_cfg.get("conf", 0.25)),
        "imgsz": int(imgsz or train_cfg.get("imgsz", 640)),
        "augment": use_augment,
    }
