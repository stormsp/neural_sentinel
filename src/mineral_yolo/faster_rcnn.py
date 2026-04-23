from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.transforms import functional as TF

from .config import load_config, resolve_path
from .metrics import evaluate_yolo_predictions, save_metrics_summary

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


MODEL_BUILDERS = {
    "resnet50_fpn_v2": lambda: fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
    "mobilenet_v3_large_320_fpn": lambda: fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    ),
}


def _list_images(path: Path) -> list[Path]:
    return sorted([item for item in path.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES])


def _read_yolo_boxes(label_path: Path, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not label_path.exists():
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
        )

    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
        )

    boxes: list[list[float]] = []
    labels: list[int] = []
    for line in content.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        xc = float(parts[1]) * width
        yc = float(parts[2]) * height
        w = float(parts[3]) * width
        h = float(parts[4]) * height
        x1 = max(0.0, xc - (w / 2.0))
        y1 = max(0.0, yc - (h / 2.0))
        x2 = min(float(width), xc + (w / 2.0))
        y2 = min(float(height), yc + (h / 2.0))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(class_id + 1)

    if not boxes:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
        )
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)


class DetectionTileDataset(Dataset):
    def __init__(self, image_dir: Path, label_dir: Path) -> None:
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.images = _list_images(image_dir)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image_path = self.images[index]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image_tensor = TF.pil_to_tensor(image).float() / 255.0
        boxes, labels = _read_yolo_boxes(self.label_dir / f"{image_path.stem}.txt", width, height)
        area = (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if boxes.numel() > 0
            else torch.zeros((0,), dtype=torch.float32)
        )
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((labels.shape[0],), dtype=torch.int64),
        }
        return image_tensor, target


def _collate_fn(batch: Iterable[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    images, targets = zip(*batch)
    return list(images), list(targets)


def _build_model(backbone: str = "resnet50_fpn_v2") -> nn.Module:
    if backbone not in MODEL_BUILDERS:
        available = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unsupported Faster R-CNN backbone '{backbone}'. Available: {available}")

    model = MODEL_BUILDERS[backbone]()
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def _load_model(weights_path: Path, device: torch.device, backbone: str | None = None) -> nn.Module:
    checkpoint = torch.load(weights_path, map_location=device)
    if isinstance(checkpoint, dict):
        resolved_backbone = backbone or checkpoint.get("backbone", "resnet50_fpn_v2")
        state_dict = checkpoint["model_state"]
    else:
        resolved_backbone = backbone or "resnet50_fpn_v2"
        state_dict = checkpoint
    model = _build_model(resolved_backbone)
    model.load_state_dict(state_dict)
    model.to(device)
    return model


def _train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    for images, targets in loader:
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu().item())
        steps += 1
    return total_loss / max(steps, 1)


def _xyxy_to_yolo(box: torch.Tensor, width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box.tolist()
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return xc, yc, w, h


@torch.inference_mode()
def _predict_split(
    model: nn.Module,
    image_dir: Path,
    output_label_dir: Path,
    device: torch.device,
    score_threshold: float,
) -> None:
    output_label_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for image_path in _list_images(image_dir):
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image_tensor = TF.pil_to_tensor(image).float() / 255.0
        output = model([image_tensor.to(device)])[0]
        boxes = output["boxes"].detach().cpu()
        labels = output["labels"].detach().cpu()
        scores = output["scores"].detach().cpu()
        lines: list[str] = []
        for box, label, score in zip(boxes, labels, scores):
            if float(score) < score_threshold:
                continue
            if int(label.item()) != 1:
                continue
            xc, yc, w, h = _xyxy_to_yolo(box, width, height)
            lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {float(score):.6f}")
        (output_label_dir / f"{image_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")


@torch.inference_mode()
def predict_faster_rcnn(
    config: dict[str, Any],
    weights_path: str | Path,
    source_dir: str | Path,
    output_dir: str | Path,
    score_threshold: float = 0.5,
    backbone: str | None = None,
) -> dict[str, Any]:
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    image_output_dir = output_dir / "images"
    label_output_dir = output_dir / "labels"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    label_output_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = config.get("training", {})
    device_name = train_cfg.get("device", "cpu")
    if str(device_name).isdigit() and torch.cuda.is_available():
        device = torch.device(f"cuda:{device_name}")
    elif str(device_name).startswith("cuda") and torch.cuda.is_available():
        device = torch.device(str(device_name))
    elif torch.cuda.is_available() and str(device_name) != "cpu":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    model = _load_model(Path(weights_path), device, backbone=backbone)
    model.eval()

    prediction_count = 0
    for image_path in _list_images(source_dir):
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image_tensor = TF.pil_to_tensor(image).float() / 255.0
        output = model([image_tensor.to(device)])[0]
        boxes = output["boxes"].detach().cpu()
        labels = output["labels"].detach().cpu()
        scores = output["scores"].detach().cpu()

        rendered = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        lines: list[str] = []
        for box, label, score in zip(boxes, labels, scores):
            if float(score) < score_threshold or int(label.item()) != 1:
                continue
            x1, y1, x2, y2 = box.tolist()
            cv2.rectangle(rendered, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
            cv2.putText(
                rendered,
                f"{float(score):.2f}",
                (int(x1), max(0, int(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
            )
            xc, yc, w, h = _xyxy_to_yolo(box, width, height)
            lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {float(score):.6f}")
            prediction_count += 1

        cv2.imwrite(str(image_output_dir / image_path.name), rendered)
        (label_output_dir / f"{image_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "weights_path": str(weights_path),
        "score_threshold": score_threshold,
        "backbone": backbone,
        "prediction_count": prediction_count,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _evaluate_thresholds(
    model: nn.Module,
    output_dir: Path,
    split: str,
    device: torch.device,
    thresholds: list[float],
) -> dict[str, Any]:
    image_dir = output_dir / "tiles" / "images" / split
    gt_dir = output_dir / "tiles" / "labels" / split
    best_summary: dict[str, Any] | None = None
    for threshold in thresholds:
        pred_dir = output_dir / "runs" / f"faster_rcnn_{split}_{str(threshold).replace('.', '_')}" / "labels"
        _predict_split(model, image_dir=image_dir, output_label_dir=pred_dir, device=device, score_threshold=threshold)
        summary = evaluate_yolo_predictions(pred_dir, gt_dir, confidence_threshold=0.0)
        summary["score_threshold"] = threshold
        if best_summary is None or float(summary["f1"]) > float(best_summary["f1"]):
            best_summary = summary
    assert best_summary is not None
    return best_summary


def train_faster_rcnn(
    config_path: str | Path,
    epochs: int = 8,
    batch_size: int = 2,
    lr: float = 1e-4,
    run_name: str | None = None,
    backbone: str = "resnet50_fpn_v2",
) -> dict[str, Any]:
    config = load_config(config_path)
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    run_dir = output_dir / "runs" / (run_name or "faster_rcnn_resnet50_fpn_v2")
    run_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = DetectionTileDataset(output_dir / "tiles" / "images" / "train", output_dir / "tiles" / "labels" / "train")
    val_dataset = DetectionTileDataset(output_dir / "tiles" / "images" / "val", output_dir / "tiles" / "labels" / "val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(backbone).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_path = run_dir / "best_faster_rcnn.pt"
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]
    best_val_summary: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, optimizer, device)
        val_summary = _evaluate_thresholds(model, output_dir, "val", device, thresholds)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_precision": float(val_summary["precision"]),
            "val_recall": float(val_summary["recall"]),
            "val_f1": float(val_summary["f1"]),
            "val_score_threshold": float(val_summary["score_threshold"]),
        }
        history.append(record)
        if float(val_summary["f1"]) > best_f1:
            best_f1 = float(val_summary["f1"])
            best_val_summary = val_summary
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "backbone": backbone,
                    "best_val_summary": val_summary,
                },
                best_path,
            )

    history_path = run_dir / "history.json"
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    last_path = run_dir / "last_faster_rcnn.pt"
    torch.save({"model_state": model.state_dict(), "epoch": epochs, "backbone": backbone}, last_path)

    test_summary = evaluate_faster_rcnn(
        config_path=config_path,
        weights_path=best_path,
        split="test",
        score_threshold=float(best_val_summary["score_threshold"]) if best_val_summary else 0.5,
        run_name=run_dir.name,
        backbone=backbone,
    )
    summary = {
        "run_dir": str(run_dir),
        "best_weights": str(best_path),
        "last_weights": str(last_path),
        "backbone": backbone,
        "best_val_summary": best_val_summary,
        "test_summary": test_summary["metrics_summary"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def evaluate_faster_rcnn(
    config_path: str | Path,
    weights_path: str | Path,
    split: str = "test",
    score_threshold: float = 0.5,
    run_name: str | None = None,
    backbone: str | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(Path(weights_path), device, backbone=backbone)

    prediction_dir = output_dir / "runs" / (run_name or "faster_rcnn_resnet50_fpn_v2") / f"predict_{split}"
    predict_faster_rcnn(
        config=config,
        weights_path=weights_path,
        source_dir=output_dir / "tiles" / "images" / split,
        output_dir=prediction_dir,
        score_threshold=score_threshold,
        backbone=backbone,
    )

    metrics_summary = evaluate_yolo_predictions(
        prediction_dir=prediction_dir / "labels",
        ground_truth_dir=output_dir / "tiles" / "labels" / split,
        confidence_threshold=0.0,
    )
    metrics_summary["score_threshold"] = score_threshold
    save_metrics_summary(prediction_dir / "metrics_summary.json", metrics_summary)
    return {
        "prediction_dir": str(prediction_dir),
        "backbone": backbone,
        "metrics_summary": metrics_summary,
    }
