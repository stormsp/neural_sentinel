from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from .config import load_config, resolve_path
from .metrics import save_metrics_summary


@dataclass
class TileSample:
    image_path: Path
    label: int
    image_id: str


class TileBinaryDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    def __init__(self, samples: list[TileSample], transform: transforms.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        tensor = self.transform(image)
        label = torch.tensor(float(sample.label), dtype=torch.float32)
        return tensor, label, sample.image_id


class TileInferenceDataset(Dataset[tuple[torch.Tensor, str]]):
    def __init__(self, image_paths: list[Path], transform: transforms.Compose):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image)
        return tensor, image_path.stem


def _build_samples(tiles_root: Path, split: str) -> list[TileSample]:
    image_dir = tiles_root / "images" / split
    label_dir = tiles_root / "labels" / split
    samples: list[TileSample] = []
    for image_path in sorted(image_dir.glob("*.png")):
        label_path = label_dir / f"{image_path.stem}.txt"
        label = 0
        if label_path.exists() and label_path.read_text(encoding="utf-8").strip():
            label = 1
        samples.append(TileSample(image_path=image_path, label=label, image_id=image_path.stem))
    return samples


def _resolve_backbone_weights(backbone: str):
    if backbone == "resnet18":
        return models.ResNet18_Weights.DEFAULT
    if backbone == "efficientnet_b0":
        return models.EfficientNet_B0_Weights.DEFAULT
    if backbone == "efficientnet_b2":
        return models.EfficientNet_B2_Weights.DEFAULT
    raise ValueError(f"Unsupported classifier backbone: {backbone}")


def _build_model(backbone: str) -> nn.Module:
    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 1)
        return model
    if backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
        return model
    if backbone == "efficientnet_b2":
        model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
        return model
    raise ValueError(f"Unsupported classifier backbone: {backbone}")


def _build_transforms(backbone: str, imgsz: int, training: bool) -> transforms.Compose:
    weights = _resolve_backbone_weights(backbone)
    mean = weights.transforms().mean
    std = weights.transforms().std
    steps: list[Any] = [transforms.Resize((imgsz, imgsz))]
    if training:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return transforms.Compose(steps)


def _prediction_metrics(targets: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (probs >= threshold).astype(np.int32)
    targets_i = targets.astype(np.int32)
    tp = int(((preds == 1) & (targets_i == 1)).sum())
    fp = int(((preds == 1) & (targets_i == 0)).sum())
    fn = int(((preds == 0) & (targets_i == 1)).sum())
    tn = int(((preds == 0) & (targets_i == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(1, len(targets_i))
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_targets: list[float] = []
    all_probs: list[float] = []
    image_probs: dict[str, float] = {}

    for images, labels, image_ids in loader:
        images = images.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(training):
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        total_loss += float(loss.item()) * len(labels_np)
        all_targets.extend(float(v) for v in labels_np.tolist())
        all_probs.extend(float(v) for v in probs.tolist())
        for image_id, prob in zip(image_ids, probs.tolist()):
            image_probs[str(image_id)] = float(prob)

    targets_np = np.array(all_targets, dtype=np.float32)
    probs_np = np.array(all_probs, dtype=np.float32)
    metrics = _prediction_metrics(targets_np, probs_np, threshold=0.5)
    metrics["loss"] = total_loss / max(1, len(all_targets))
    metrics["image_probs"] = image_probs
    return metrics


def _find_best_threshold(targets: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    candidates = np.linspace(0.1, 0.9, 17)
    best = None
    for threshold in candidates:
        metrics = _prediction_metrics(targets, probs, float(threshold))
        if best is None or (metrics["f1"], metrics["precision"], metrics["recall"]) > (
            best["f1"],
            best["precision"],
            best["recall"],
        ):
            best = metrics
    assert best is not None
    return best


def _collect_image_paths(source_dir: str | Path) -> list[Path]:
    source_dir = Path(source_dir)
    return sorted(
        [
            path
            for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        ]
    )


def _resolve_device(config: dict[str, Any]) -> torch.device:
    device_name = config.get("training", {}).get("device", "cpu")
    if str(device_name).isdigit() and torch.cuda.is_available():
        return torch.device(f"cuda:{device_name}")
    if str(device_name).startswith("cuda") and torch.cuda.is_available():
        return torch.device(str(device_name))
    if torch.cuda.is_available() and str(device_name) != "cpu":
        return torch.device("cuda:0")
    return torch.device("cpu")


def _predict_probs_for_images(
    model: nn.Module,
    image_paths: Iterable[Path],
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, float]:
    dataset = TileInferenceDataset(list(image_paths), transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    results: dict[str, float] = {}
    with torch.no_grad():
        for images, image_ids in loader:
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            for image_id, prob in zip(image_ids, probs.tolist()):
                results[str(image_id)] = float(prob)
    return results


def train_tile_classifier(
    config_path: str | Path,
    backbone: str = "resnet18",
    epochs: int = 8,
    batch_size: int = 32,
    imgsz: int = 224,
    lr: float = 3e-4,
    run_name: str | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    tiles_root = output_dir / "tiles"

    run_name = run_name or f"tile_classifier_{backbone}"
    run_dir = output_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_samples = _build_samples(tiles_root, "train")
    val_samples = _build_samples(tiles_root, "val")
    test_samples = _build_samples(tiles_root, "test")

    train_transform = _build_transforms(backbone, imgsz, training=True)
    eval_transform = _build_transforms(backbone, imgsz, training=False)

    train_dataset = TileBinaryDataset(train_samples, train_transform)
    val_dataset = TileBinaryDataset(val_samples, eval_transform)
    test_dataset = TileBinaryDataset(test_samples, eval_transform)

    labels = np.array([sample.label for sample in train_samples], dtype=np.int32)
    class_counts = np.bincount(labels, minlength=2)
    weights = np.array([1.0 / max(1, class_counts[label]) for label in labels], dtype=np.float32)
    sampler = WeightedRandomSampler(weights=torch.as_tensor(weights), num_samples=len(train_samples), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = _resolve_device(config)

    model = _build_model(backbone).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_threshold = 0.5
    best_weights = run_dir / "best_classifier.pt"
    best_val_probs: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(model, train_loader, device, criterion, optimizer)
        val_metrics = _run_epoch(model, val_loader, device, criterion, optimizer=None)

        val_targets = np.array([sample.label for sample in val_samples], dtype=np.float32)
        val_probs = np.array([val_metrics["image_probs"][sample.image_id] for sample in val_samples], dtype=np.float32)
        best_val = _find_best_threshold(val_targets, val_probs)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "train_f1": train_metrics["f1"],
                "val_loss": val_metrics["loss"],
                "val_precision": best_val["precision"],
                "val_recall": best_val["recall"],
                "val_f1": best_val["f1"],
                "val_threshold": best_val["threshold"],
            }
        )

        if best_val["f1"] > best_f1:
            best_f1 = best_val["f1"]
            best_threshold = float(best_val["threshold"])
            best_val_probs = dict(val_metrics["image_probs"])
            torch.save({"model_state": model.state_dict(), "backbone": backbone, "imgsz": imgsz}, best_weights)

    checkpoint = torch.load(best_weights, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = _run_epoch(model, test_loader, device, criterion, optimizer=None)
    test_targets = np.array([sample.label for sample in test_samples], dtype=np.float32)
    test_probs = np.array([test_metrics["image_probs"][sample.image_id] for sample in test_samples], dtype=np.float32)
    test_best = _prediction_metrics(test_targets, test_probs, threshold=best_threshold)

    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "val_probs.json").write_text(json.dumps(best_val_probs, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "test_probs.json").write_text(json.dumps(test_metrics["image_probs"], ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "config": str(Path(config_path)),
        "run_dir": str(run_dir),
        "backbone": backbone,
        "epochs": epochs,
        "batch_size": batch_size,
        "imgsz": imgsz,
        "learning_rate": lr,
        "device": str(device),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "best_threshold": best_threshold,
        "best_weights": str(best_weights),
        "best_val_f1": best_f1,
        "test_metrics": test_best,
    }
    save_metrics_summary(run_dir / "summary.json", summary)
    return summary


def predict_tile_classifier_source(
    config_path: str | Path,
    classifier_run_dir: str | Path,
    source_dir: str | Path,
    output_json: str | Path | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    config = load_config(config_path)
    classifier_run_dir = Path(classifier_run_dir)
    classifier_summary = json.loads((classifier_run_dir / "summary.json").read_text(encoding="utf-8"))
    checkpoint_path = Path(classifier_summary["best_weights"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    backbone = str(checkpoint.get("backbone", classifier_summary.get("backbone", "resnet18")))
    imgsz = int(checkpoint.get("imgsz", classifier_summary.get("imgsz", 224)))

    device = _resolve_device(config)
    model = _build_model(backbone).to(device)
    model.load_state_dict(checkpoint["model_state"])
    transform = _build_transforms(backbone, imgsz, training=False)
    image_paths = _collect_image_paths(source_dir)
    probs = _predict_probs_for_images(model, image_paths, transform, device=device, batch_size=batch_size)

    used_threshold = float(classifier_summary.get("best_threshold", 0.5))
    positives = sum(1 for score in probs.values() if score >= used_threshold)
    summary = {
        "config_path": str(Path(config_path)),
        "classifier_run_dir": str(classifier_run_dir),
        "source_dir": str(Path(source_dir)),
        "images": len(image_paths),
        "backbone": backbone,
        "imgsz": imgsz,
        "threshold": used_threshold,
        "positives_at_best_threshold": positives,
        "probs": probs,
    }
    if output_json is not None:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["output_json"] = str(output_path)
    return summary


def gate_detector_predictions_with_scores(
    detector_prediction_dir: str | Path,
    image_scores: dict[str, float],
    tile_threshold: float,
    detection_conf_threshold: float = 0.0,
    max_boxes_per_image: int | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    detector_prediction_dir = Path(detector_prediction_dir)
    source_labels = detector_prediction_dir / "labels" if (detector_prediction_dir / "labels").exists() else detector_prediction_dir
    gated_dir = Path(output_dir) if output_dir is not None else detector_prediction_dir.parent / f"{detector_prediction_dir.name}_cls_gate"
    gated_labels = gated_dir / "labels"
    gated_labels.mkdir(parents=True, exist_ok=True)

    images_total = 0
    images_kept = 0
    boxes_input = 0
    boxes_kept = 0
    for source_path in sorted(source_labels.glob("*.txt")):
        image_id = source_path.stem
        images_total += 1
        score = float(image_scores.get(image_id, 0.0))
        kept_lines: list[str] = []
        raw_lines = [line for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        boxes_input += len(raw_lines)
        if score >= tile_threshold:
            candidate_lines: list[tuple[float, str]] = []
            for line in raw_lines:
                parts = line.split()
                conf = float(parts[5]) if len(parts) >= 6 else 0.0
                if conf >= detection_conf_threshold:
                    candidate_lines.append((conf, line))
            candidate_lines.sort(key=lambda item: item[0], reverse=True)
            limited = candidate_lines[:max_boxes_per_image] if max_boxes_per_image else candidate_lines
            kept_lines = [line for _, line in limited]
            if kept_lines:
                images_kept += 1
                boxes_kept += len(kept_lines)
        (gated_labels / source_path.name).write_text("\n".join(kept_lines), encoding="utf-8")

    summary = {
        "detector_prediction_dir": str(detector_prediction_dir),
        "gated_prediction_dir": str(gated_dir),
        "tile_threshold": float(tile_threshold),
        "detection_conf_threshold": float(detection_conf_threshold),
        "max_boxes_per_image": int(max_boxes_per_image) if max_boxes_per_image else None,
        "images_total": images_total,
        "images_kept": images_kept,
        "boxes_input": boxes_input,
        "boxes_kept": boxes_kept,
    }
    save_metrics_summary(gated_dir / "summary.json", summary)
    return summary


def gate_detector_predictions_with_classifier(
    config_path: str | Path,
    classifier_run_dir: str | Path,
    detector_prediction_dir: str | Path,
    split: str = "test",
    threshold: float | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    classifier_run_dir = Path(classifier_run_dir)
    detector_prediction_dir = Path(detector_prediction_dir)

    test_probs = json.loads((classifier_run_dir / f"{split}_probs.json").read_text(encoding="utf-8"))
    classifier_summary = json.loads((classifier_run_dir / "summary.json").read_text(encoding="utf-8"))
    used_threshold = float(threshold if threshold is not None else classifier_summary["best_threshold"])

    gt_labels = output_dir / "tiles" / "labels" / split
    gated_dir = detector_prediction_dir.parent / f"{detector_prediction_dir.name}_cls_gate_{split}"
    gate_summary = gate_detector_predictions_with_scores(
        detector_prediction_dir=detector_prediction_dir,
        image_scores=test_probs,
        tile_threshold=used_threshold,
        detection_conf_threshold=0.0,
        max_boxes_per_image=None,
        output_dir=gated_dir,
    )

    from .metrics import evaluate_yolo_predictions

    metrics = evaluate_yolo_predictions(gated_dir / "labels", gt_labels, iou_threshold=0.5, confidence_threshold=0.0)
    summary = {
        "classifier_run_dir": str(classifier_run_dir),
        "detector_prediction_dir": str(detector_prediction_dir),
        "gated_prediction_dir": str(gated_dir),
        "split": split,
        "threshold": used_threshold,
        "images_total": gate_summary["images_total"],
        "images_kept": gate_summary["images_kept"],
        "boxes_input": gate_summary["boxes_input"],
        "boxes_kept": gate_summary["boxes_kept"],
        "metrics": metrics,
    }
    save_metrics_summary(gated_dir / "summary.json", summary)
    return summary
