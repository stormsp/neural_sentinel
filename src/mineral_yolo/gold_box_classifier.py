from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from PIL import Image
from pyproj import Transformer
from rasterio.windows import Window, bounds as window_bounds
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import load_config, resolve_path
from .gold_blindtest import (
    _load_geojson_features,
    _parse_tile_offsets,
    _point_in_bbox,
    _prediction_bbox_geo,
    _read_prediction_labels,
    evaluate_gold_anomalies_against_predictions,
    summarize_prediction_boxes_against_gold_points,
)
from .metrics import save_metrics_summary
from .tile_classifier import (
    _build_model,
    _build_transforms,
    _find_best_threshold,
    _prediction_metrics,
    _resolve_device,
)


@dataclass
class DetectionCropSample:
    image_path: Path
    bbox_norm: tuple[float, float, float, float]
    label: int
    sample_id: str
    scene_name: str
    tile_name: str
    box_index: int
    detector_conf: float


class DetectionCropDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    def __init__(
        self,
        samples: list[DetectionCropSample],
        transform,
        pad_ratio: float = 0.15,
    ):
        self.samples = samples
        self.transform = transform
        self.pad_ratio = float(pad_ratio)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        crop = _crop_from_bbox_norm(image, sample.bbox_norm, pad_ratio=self.pad_ratio)
        tensor = self.transform(crop)
        label = torch.tensor(float(sample.label), dtype=torch.float32)
        return tensor, label, sample.sample_id


class DetectionCropInferenceDataset(Dataset[tuple[torch.Tensor, str]]):
    def __init__(
        self,
        samples: list[DetectionCropSample],
        transform,
        pad_ratio: float = 0.15,
    ):
        self.samples = samples
        self.transform = transform
        self.pad_ratio = float(pad_ratio)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        crop = _crop_from_bbox_norm(image, sample.bbox_norm, pad_ratio=self.pad_ratio)
        tensor = self.transform(crop)
        return tensor, sample.sample_id


def _crop_from_bbox_norm(
    image: Image.Image,
    bbox_norm: tuple[float, float, float, float],
    pad_ratio: float = 0.15,
) -> Image.Image:
    width, height = image.size
    xc, yc, bw, bh = bbox_norm
    x1 = (xc - bw / 2.0) * width
    y1 = (yc - bh / 2.0) * height
    x2 = (xc + bw / 2.0) * width
    y2 = (yc + bh / 2.0) * height

    pad_x = (x2 - x1) * pad_ratio
    pad_y = (y2 - y1) * pad_ratio
    x1 = max(0, int(round(x1 - pad_x)))
    y1 = max(0, int(round(y1 - pad_y)))
    x2 = min(width, int(round(x2 + pad_x)))
    y2 = min(height, int(round(y2 + pad_y)))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return image.crop((x1, y1, x2, y2))


def _split_samples_stratified(
    samples: list[DetectionCropSample],
    val_fraction: float,
    test_fraction: float,
    random_seed: int,
) -> dict[str, list[DetectionCropSample]]:
    rng = random.Random(int(random_seed))
    by_label: dict[int, list[DetectionCropSample]] = {0: [], 1: []}
    for sample in samples:
        by_label[int(sample.label)].append(sample)

    splits: dict[str, list[DetectionCropSample]] = {"train": [], "val": [], "test": []}
    for label, label_samples in by_label.items():
        rng.shuffle(label_samples)
        total = len(label_samples)
        test_count = max(1, int(round(total * test_fraction))) if total >= 3 else max(0, total // 3)
        val_count = max(1, int(round(total * val_fraction))) if total >= 3 else max(0, (total - test_count) // 2)
        if test_count + val_count >= total and total > 2:
            if test_count > val_count:
                test_count -= 1
            else:
                val_count -= 1
        test_samples = label_samples[:test_count]
        val_samples = label_samples[test_count : test_count + val_count]
        train_samples = label_samples[test_count + val_count :]
        splits["train"].extend(train_samples)
        splits["val"].extend(val_samples)
        splits["test"].extend(test_samples)

    rng.shuffle(splits["train"])
    rng.shuffle(splits["val"])
    rng.shuffle(splits["test"])
    return splits


def _collect_scene_points(config_path: str | Path, points_geojson: str | Path) -> tuple[list[tuple[float, float, str]], Any]:
    config = load_config(config_path)
    raster_path = resolve_path(config, config["data"]["raster_path"])
    if raster_path is None:
        raise ValueError("data.raster_path is missing in config")
    point_features = _load_geojson_features(points_geojson)
    dataset = rasterio.open(raster_path)
    transformer = Transformer.from_crs("EPSG:4326", dataset.crs, always_xy=True)
    raster_bbox = dataset.bounds
    scene_points: list[tuple[float, float, str]] = []
    for feature in point_features:
        coords = feature.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        x, y = transformer.transform(lon, lat)
        if not _point_in_bbox(x, y, (raster_bbox.left, raster_bbox.bottom, raster_bbox.right, raster_bbox.top)):
            continue
        point_id = str(feature.get("properties", {}).get("point_id", ""))
        scene_points.append((float(x), float(y), point_id))
    return scene_points, dataset


def build_gold_box_dataset(
    multidate_summary_path: str | Path,
    points_geojson: str | Path,
    output_dir: str | Path,
    confidence_threshold: float = 0.2,
    val_fraction: float = 0.2,
    test_fraction: float = 0.1,
    random_seed: int = 42,
) -> dict[str, Any]:
    multidate_summary = json.loads(Path(multidate_summary_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples: list[DetectionCropSample] = []
    per_scene: dict[str, dict[str, int]] = {}

    for scene in multidate_summary["scene_results"]:
        config_path = Path(scene["config_path"])
        staging_dir = Path(scene["staging"]["staging_dir"])
        prediction_dir = Path(scene["prediction"]["prediction_dir"])
        project_name = str(load_config(config_path)["project"]["name"])
        scene_points, dataset = _collect_scene_points(config_path, points_geojson)
        tile_size = int(load_config(config_path)["preprocessing"]["tile_size"])
        scene_positive = 0
        scene_negative = 0
        try:
            for label_path in _read_prediction_labels(prediction_dir):
                tile_name = label_path.stem
                image_path = staging_dir / f"{tile_name}.png"
                if not image_path.exists():
                    continue
                offsets = _parse_tile_offsets(tile_name)
                if offsets is None:
                    continue
                row_off, col_off = offsets
                tile_bounds = window_bounds(Window(col_off, row_off, tile_size, tile_size), dataset.transform)
                lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                for box_index, line in enumerate(lines):
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    detector_conf = float(parts[5]) if len(parts) >= 6 else 0.0
                    if detector_conf < confidence_threshold:
                        continue
                    xc, yc, bw, bh = map(float, parts[1:5])
                    bbox_geo = _prediction_bbox_geo(tile_bounds, xc, yc, bw, bh)
                    matched_ids = [point_id for x, y, point_id in scene_points if _point_in_bbox(x, y, bbox_geo)]
                    label = 1 if matched_ids else 0
                    if label:
                        scene_positive += 1
                    else:
                        scene_negative += 1
                    sample_id = f"{scene['project_name']}__{tile_name}__box{box_index:02d}"
                    samples.append(
                        DetectionCropSample(
                            image_path=image_path,
                            bbox_norm=(xc, yc, bw, bh),
                            label=label,
                            sample_id=sample_id,
                            scene_name=scene["project_name"],
                            tile_name=tile_name,
                            box_index=box_index,
                            detector_conf=detector_conf,
                        )
                    )
        finally:
            dataset.close()

        per_scene[scene["project_name"]] = {
            "positive_boxes": scene_positive,
            "negative_boxes": scene_negative,
            "total_boxes": scene_positive + scene_negative,
            "project_name": project_name,
        }

    splits = _split_samples_stratified(
        samples,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        random_seed=random_seed,
    )

    metadata = {
        "multidate_summary_path": str(Path(multidate_summary_path)),
        "points_geojson": str(Path(points_geojson)),
        "output_dir": str(output_dir),
        "confidence_threshold": float(confidence_threshold),
        "val_fraction": float(val_fraction),
        "test_fraction": float(test_fraction),
        "random_seed": int(random_seed),
        "counts": {
            split: {
                "total": len(split_samples),
                "positive": sum(1 for sample in split_samples if sample.label == 1),
                "negative": sum(1 for sample in split_samples if sample.label == 0),
            }
            for split, split_samples in splits.items()
        },
        "per_scene": per_scene,
        "splits": {
            split: [
                {
                    "sample_id": sample.sample_id,
                    "image_path": str(sample.image_path),
                    "bbox_norm": list(sample.bbox_norm),
                    "label": int(sample.label),
                    "scene_name": sample.scene_name,
                    "tile_name": sample.tile_name,
                    "box_index": int(sample.box_index),
                    "detector_conf": float(sample.detector_conf),
                }
                for sample in split_samples
            ]
            for split, split_samples in splits.items()
        },
    }
    metadata_path = output_dir / "dataset.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata["dataset_json"] = str(metadata_path)
    return metadata


def _load_box_samples(dataset_json_path: str | Path) -> dict[str, list[DetectionCropSample]]:
    metadata = json.loads(Path(dataset_json_path).read_text(encoding="utf-8"))
    result: dict[str, list[DetectionCropSample]] = {}
    for split, items in metadata["splits"].items():
        result[split] = [
            DetectionCropSample(
                image_path=Path(item["image_path"]),
                bbox_norm=tuple(float(v) for v in item["bbox_norm"]),
                label=int(item["label"]),
                sample_id=str(item["sample_id"]),
                scene_name=str(item["scene_name"]),
                tile_name=str(item["tile_name"]),
                box_index=int(item["box_index"]),
                detector_conf=float(item.get("detector_conf", 0.0)),
            )
            for item in items
        ]
    return result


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
    sample_probs: dict[str, float] = {}

    for images, labels, sample_ids in loader:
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
        for sample_id, prob in zip(sample_ids, probs.tolist()):
            sample_probs[str(sample_id)] = float(prob)

    targets_np = np.array(all_targets, dtype=np.float32)
    probs_np = np.array(all_probs, dtype=np.float32)
    metrics = _prediction_metrics(targets_np, probs_np, threshold=0.5)
    metrics["loss"] = total_loss / max(1, len(all_targets))
    metrics["sample_probs"] = sample_probs
    return metrics


def train_gold_box_classifier(
    dataset_json_path: str | Path,
    config_path: str | Path,
    run_dir: str | Path,
    backbone: str = "resnet18",
    epochs: int = 12,
    batch_size: int = 32,
    imgsz: int = 224,
    lr: float = 3e-4,
    pad_ratio: float = 0.15,
) -> dict[str, Any]:
    splits = _load_box_samples(dataset_json_path)
    train_samples = splits["train"]
    val_samples = splits["val"]
    test_samples = splits["test"]

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    device = _resolve_device(config)

    train_transform = _build_transforms(backbone, imgsz, training=True)
    eval_transform = _build_transforms(backbone, imgsz, training=False)

    train_dataset = DetectionCropDataset(train_samples, train_transform, pad_ratio=pad_ratio)
    val_dataset = DetectionCropDataset(val_samples, eval_transform, pad_ratio=pad_ratio)
    test_dataset = DetectionCropDataset(test_samples, eval_transform, pad_ratio=pad_ratio)

    labels = np.array([sample.label for sample in train_samples], dtype=np.int32)
    class_counts = np.bincount(labels, minlength=2)
    weights = np.array([1.0 / max(1, class_counts[label]) for label in labels], dtype=np.float32)
    sampler = WeightedRandomSampler(weights=torch.as_tensor(weights), num_samples=len(train_samples), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = _build_model(backbone).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_threshold = 0.5
    best_weights = run_dir / "best_box_classifier.pt"
    best_val_probs: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(model, train_loader, device, criterion, optimizer)
        val_metrics = _run_epoch(model, val_loader, device, criterion, optimizer=None)

        val_targets = np.array([sample.label for sample in val_samples], dtype=np.float32)
        val_probs = np.array([val_metrics["sample_probs"][sample.sample_id] for sample in val_samples], dtype=np.float32)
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
            best_val_probs = dict(val_metrics["sample_probs"])
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "backbone": backbone,
                    "imgsz": imgsz,
                    "pad_ratio": float(pad_ratio),
                },
                best_weights,
            )

    checkpoint = torch.load(best_weights, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = _run_epoch(model, test_loader, device, criterion, optimizer=None)
    test_targets = np.array([sample.label for sample in test_samples], dtype=np.float32)
    test_probs = np.array([test_metrics["sample_probs"][sample.sample_id] for sample in test_samples], dtype=np.float32)
    test_best = _prediction_metrics(test_targets, test_probs, threshold=best_threshold)

    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "val_probs.json").write_text(json.dumps(best_val_probs, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "test_probs.json").write_text(json.dumps(test_metrics["sample_probs"], ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "dataset_json_path": str(Path(dataset_json_path)),
        "config_path": str(Path(config_path)),
        "run_dir": str(run_dir),
        "backbone": backbone,
        "epochs": epochs,
        "batch_size": batch_size,
        "imgsz": imgsz,
        "learning_rate": lr,
        "device": str(device),
        "pad_ratio": float(pad_ratio),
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


def score_gold_box_classifier(
    multidate_summary_path: str | Path,
    classifier_run_dir: str | Path,
    output_json: str | Path,
    pad_ratio: float | None = None,
) -> dict[str, Any]:
    multidate_summary = json.loads(Path(multidate_summary_path).read_text(encoding="utf-8"))
    classifier_run_dir = Path(classifier_run_dir)
    classifier_summary = json.loads((classifier_run_dir / "summary.json").read_text(encoding="utf-8"))
    checkpoint_path = Path(classifier_summary["best_weights"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    backbone = str(checkpoint.get("backbone", classifier_summary.get("backbone", "resnet18")))
    imgsz = int(checkpoint.get("imgsz", classifier_summary.get("imgsz", 224)))
    used_pad_ratio = float(pad_ratio if pad_ratio is not None else checkpoint.get("pad_ratio", classifier_summary.get("pad_ratio", 0.15)))

    # device is irrelevant for scoring speed here; use CPU-safe load if CUDA unavailable
    config = load_config(multidate_summary["scene_results"][0]["config_path"])
    device = _resolve_device(config)
    model = _build_model(backbone).to(device)
    model.load_state_dict(checkpoint["model_state"])
    transform = _build_transforms(backbone, imgsz, training=False)

    scene_summaries: list[dict[str, Any]] = []
    all_scores: dict[str, dict[str, list[float]]] = {}
    for scene in multidate_summary["scene_results"]:
        scene_name = scene["project_name"]
        staging_dir = Path(scene["staging"]["staging_dir"])
        prediction_dir = Path(scene["prediction"]["prediction_dir"])
        samples: list[DetectionCropSample] = []
        for label_path in _read_prediction_labels(prediction_dir):
            image_path = staging_dir / f"{label_path.stem}.png"
            if not image_path.exists():
                continue
            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for box_index, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                det_conf = float(parts[5]) if len(parts) >= 6 else 0.0
                sample_id = f"{scene_name}__{label_path.stem}__box{box_index:02d}"
                samples.append(
                    DetectionCropSample(
                        image_path=image_path,
                        bbox_norm=(xc, yc, bw, bh),
                        label=0,
                        sample_id=sample_id,
                        scene_name=scene_name,
                        tile_name=label_path.stem,
                        box_index=box_index,
                        detector_conf=det_conf,
                    )
                )

        dataset = DetectionCropInferenceDataset(samples, transform, pad_ratio=used_pad_ratio)
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        scene_scores: dict[str, list[float]] = {}
        model.eval()
        with torch.no_grad():
            for images, sample_ids in loader:
                images = images.to(device)
                logits = model(images).squeeze(1)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                for sample_id, prob in zip(sample_ids, probs.tolist()):
                    _, tile_name, box_name = str(sample_id).rsplit("__", 2)
                    box_index = int(box_name.replace("box", ""))
                    scene_scores.setdefault(tile_name, [])
                    while len(scene_scores[tile_name]) <= box_index:
                        scene_scores[tile_name].append(0.0)
                    scene_scores[tile_name][box_index] = float(prob)

        all_scores[scene_name] = scene_scores
        scene_summaries.append(
            {
                "scene_name": scene_name,
                "prediction_dir": str(prediction_dir),
                "staging_dir": str(staging_dir),
                "tiles_with_boxes": len(scene_scores),
                "boxes_scored": sum(len(v) for v in scene_scores.values()),
            }
        )

    summary = {
        "multidate_summary_path": str(Path(multidate_summary_path)),
        "classifier_run_dir": str(classifier_run_dir),
        "backbone": backbone,
        "imgsz": imgsz,
        "pad_ratio": used_pad_ratio,
        "best_threshold": float(classifier_summary["best_threshold"]),
        "scene_summaries": scene_summaries,
        "scores": all_scores,
    }
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["output_json"] = str(output_json)
    return summary


def optimize_gold_box_classifier_gating(
    score_summary_path: str | Path,
    points_geojson: str | Path,
    output_dir: str | Path,
    score_thresholds: list[float],
    max_boxes_per_image_options: list[int] | None = None,
) -> dict[str, Any]:
    score_summary = json.loads(Path(score_summary_path).read_text(encoding="utf-8"))
    multidate_summary = json.loads(Path(score_summary["multidate_summary_path"]).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    max_boxes_per_image_options = max_boxes_per_image_options or [0]

    combos: list[dict[str, Any]] = []
    best_combo: dict[str, Any] | None = None
    for score_threshold in score_thresholds:
        for max_boxes in max_boxes_per_image_options:
            combo_name = f"score_{str(score_threshold).replace('.', 'p')}__top_{max_boxes if max_boxes else 'all'}"
            combo_root = output_dir / combo_name
            union_hit_ids: set[str] = set()
            total_boxes = 0
            total_cover_boxes = 0
            covered_point_ids: set[str] = set()
            per_aoi_union: dict[str, dict[str, Any]] = {}
            scene_summaries: list[dict[str, Any]] = []

            for scene in multidate_summary["scene_results"]:
                scene_name = scene["project_name"]
                prediction_dir = Path(scene["prediction"]["prediction_dir"])
                score_map = score_summary["scores"][scene_name]
                gated_dir = combo_root / scene_name / "predict"
                gated_labels = gated_dir / "labels"
                gated_labels.mkdir(parents=True, exist_ok=True)

                for label_path in _read_prediction_labels(prediction_dir):
                    lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    box_scores = score_map.get(label_path.stem, [])
                    candidates: list[tuple[float, str]] = []
                    for idx, line in enumerate(lines):
                        score = float(box_scores[idx]) if idx < len(box_scores) else 0.0
                        if score >= score_threshold:
                            candidates.append((score, line))
                    candidates.sort(key=lambda item: item[0], reverse=True)
                    limited = candidates[:max_boxes] if max_boxes else candidates
                    kept_lines = [line for _, line in limited]
                    (gated_labels / label_path.name).write_text("\n".join(kept_lines), encoding="utf-8")

                scene_eval = evaluate_gold_anomalies_against_predictions(
                    config_path=scene["config_path"],
                    points_geojson=points_geojson,
                    prediction_dir=gated_dir,
                    output_json=combo_root / scene_name / "gold_eval_summary.json",
                    output_geojson=combo_root / scene_name / "gold_eval_points.geojson",
                )
                box_summary = summarize_prediction_boxes_against_gold_points(
                    config_path=scene["config_path"],
                    points_geojson=points_geojson,
                    prediction_dir=gated_dir,
                )
                total_boxes += int(box_summary["total_boxes"])
                total_cover_boxes += int(box_summary["boxes_covering_gold"])
                union_hit_ids.update(box_summary["hit_ids"])

                point_features = json.loads(Path(scene_eval["output_geojson"]).read_text(encoding="utf-8")).get("features", [])
                for feature in point_features:
                    props = feature.get("properties", {})
                    point_id = str(props.get("point_id", ""))
                    if not point_id:
                        continue
                    covered_point_ids.add(point_id)
                    aoi_name = str(props.get("aoi_name", "unknown"))
                    hit = bool(props.get("hit", False))
                    best_conf = float(props.get("best_conf", 0.0))
                    bucket = per_aoi_union.setdefault(aoi_name, {"points": set(), "hits": set(), "max_conf": 0.0})
                    bucket["points"].add(point_id)
                    if hit:
                        bucket["hits"].add(point_id)
                        bucket["max_conf"] = max(bucket["max_conf"], best_conf)

                scene_summaries.append(
                    {
                        "project_name": scene_name,
                        "scene_evaluation": scene_eval,
                        "box_summary": box_summary,
                    }
                )

            covered_points = len(covered_point_ids)
            hits = len(union_hit_ids)
            hit_rate = (hits / covered_points) if covered_points else 0.0
            fp_proxy = max(0, total_boxes - total_cover_boxes)
            precision_proxy = (total_cover_boxes / total_boxes) if total_boxes else 0.0
            f1_proxy = (2 * hit_rate * precision_proxy) / (hit_rate + precision_proxy) if (hit_rate + precision_proxy) > 0 else 0.0
            combo_summary = {
                "combo_name": combo_name,
                "score_threshold": float(score_threshold),
                "max_boxes_per_image": int(max_boxes) if max_boxes else None,
                "points_total": covered_points,
                "hits": hits,
                "hit_rate": hit_rate,
                "hit_ids": sorted(union_hit_ids),
                "total_boxes": total_boxes,
                "boxes_covering_gold": total_cover_boxes,
                "fp_proxy": fp_proxy,
                "precision_proxy": precision_proxy,
                "f1_proxy": f1_proxy,
                "per_aoi": {
                    aoi_name: {
                        "points": len(data["points"]),
                        "hits": len(data["hits"]),
                        "hit_rate": (len(data["hits"]) / len(data["points"])) if data["points"] else 0.0,
                        "max_conf": float(data["max_conf"]),
                    }
                    for aoi_name, data in per_aoi_union.items()
                },
                "scene_summaries": scene_summaries,
            }
            (combo_root / "summary.json").write_text(json.dumps(combo_summary, ensure_ascii=False, indent=2), encoding="utf-8")
            combos.append(combo_summary)
            if best_combo is None or (
                combo_summary["f1_proxy"],
                combo_summary["hit_rate"],
                combo_summary["precision_proxy"],
                -combo_summary["fp_proxy"],
            ) > (
                best_combo["f1_proxy"],
                best_combo["hit_rate"],
                best_combo["precision_proxy"],
                -best_combo["fp_proxy"],
            ):
                best_combo = combo_summary

    assert best_combo is not None
    report = {
        "score_summary_path": str(Path(score_summary_path)),
        "points_geojson": str(Path(points_geojson)),
        "output_dir": str(output_dir),
        "score_thresholds": [float(value) for value in score_thresholds],
        "max_boxes_per_image_options": max_boxes_per_image_options,
        "combos_tested": len(combos),
        "best_combo": best_combo,
        "top_combos": sorted(
            combos,
            key=lambda item: (item["f1_proxy"], item["hit_rate"], item["precision_proxy"], -item["fp_proxy"]),
            reverse=True,
        )[:10],
    }
    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["summary_path"] = str(report_path)
    return report


def apply_gold_box_classifier_gating(
    score_summary_path: str | Path,
    output_dir: str | Path,
    score_threshold: float,
    max_boxes_per_image: int | None = 1,
) -> dict[str, Any]:
    score_summary = json.loads(Path(score_summary_path).read_text(encoding="utf-8"))
    multidate_summary = json.loads(Path(score_summary["multidate_summary_path"]).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_summaries: list[dict[str, Any]] = []
    total_boxes = 0
    for scene in multidate_summary["scene_results"]:
        scene_name = scene["project_name"]
        prediction_dir = Path(scene["prediction"]["prediction_dir"])
        score_map = score_summary["scores"].get(scene_name, {})
        scene_output_dir = output_dir / scene_name / "predict"
        gated_labels = scene_output_dir / "labels"
        gated_labels.mkdir(parents=True, exist_ok=True)

        boxes_kept = 0
        files_with_detections = 0
        for label_path in _read_prediction_labels(prediction_dir):
            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            box_scores = score_map.get(label_path.stem, [])
            candidates: list[tuple[float, str]] = []
            for idx, line in enumerate(lines):
                score = float(box_scores[idx]) if idx < len(box_scores) else 0.0
                if score >= score_threshold:
                    candidates.append((score, line))
            candidates.sort(key=lambda item: item[0], reverse=True)
            limited = candidates[:max_boxes_per_image] if max_boxes_per_image else candidates
            kept_lines = [line for _, line in limited]
            if kept_lines:
                files_with_detections += 1
                boxes_kept += len(kept_lines)
            (gated_labels / label_path.name).write_text("\n".join(kept_lines), encoding="utf-8")

        total_boxes += boxes_kept
        scene_summaries.append(
            {
                "project_name": scene_name,
                "prediction_dir": str(scene_output_dir),
                "boxes_kept": boxes_kept,
                "files_with_detections": files_with_detections,
            }
        )

    summary = {
        "score_summary_path": str(Path(score_summary_path)),
        "output_dir": str(output_dir),
        "score_threshold": float(score_threshold),
        "max_boxes_per_image": int(max_boxes_per_image) if max_boxes_per_image else None,
        "total_boxes": total_boxes,
        "scene_summaries": scene_summaries,
    }
    save_metrics_summary(output_dir / "summary.json", summary)
    return summary


def apply_gold_box_classifier_tieband_gating(
    score_summary_path: str | Path,
    output_dir: str | Path,
    score_threshold: float,
    tie_band_delta: float = 0.0002,
    max_boxes_per_image: int | None = 3,
) -> dict[str, Any]:
    score_summary = json.loads(Path(score_summary_path).read_text(encoding="utf-8"))
    multidate_summary = json.loads(Path(score_summary["multidate_summary_path"]).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_summaries: list[dict[str, Any]] = []
    total_boxes = 0
    for scene in multidate_summary["scene_results"]:
        scene_name = scene["project_name"]
        prediction_dir = Path(scene["prediction"]["prediction_dir"])
        score_map = score_summary["scores"].get(scene_name, {})
        scene_output_dir = output_dir / scene_name / "predict"
        gated_labels = scene_output_dir / "labels"
        gated_labels.mkdir(parents=True, exist_ok=True)

        boxes_kept = 0
        files_with_detections = 0
        for label_path in _read_prediction_labels(prediction_dir):
            raw_lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            scores_for_tile = score_map.get(label_path.stem, [])
            dedup: dict[tuple[float, float, float, float], tuple[float, float, str]] = {}
            for idx, line in enumerate(raw_lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                detector_conf = float(parts[5]) if len(parts) >= 6 else 0.0
                score = float(scores_for_tile[idx]) if idx < len(scores_for_tile) else 0.0
                key = tuple(round(float(value), 6) for value in map(float, parts[1:5]))
                prev = dedup.get(key)
                candidate = (score, detector_conf, line)
                if prev is None or (score, detector_conf) > (prev[0], prev[1]):
                    dedup[key] = candidate

            candidates = [item for item in dedup.values() if item[0] >= score_threshold]
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            kept_lines: list[str] = []
            if candidates:
                top_score = candidates[0][0]
                limited = [
                    item
                    for item in candidates
                    if item[0] >= (top_score - tie_band_delta)
                ]
                if max_boxes_per_image:
                    limited = limited[:max_boxes_per_image]
                kept_lines = [line for _, _, line in limited]

            if kept_lines:
                files_with_detections += 1
                boxes_kept += len(kept_lines)
            (gated_labels / label_path.name).write_text("\n".join(kept_lines), encoding="utf-8")

        total_boxes += boxes_kept
        scene_summaries.append(
            {
                "project_name": scene_name,
                "prediction_dir": str(scene_output_dir),
                "boxes_kept": boxes_kept,
                "files_with_detections": files_with_detections,
            }
        )

    summary = {
        "score_summary_path": str(Path(score_summary_path)),
        "output_dir": str(output_dir),
        "score_threshold": float(score_threshold),
        "tie_band_delta": float(tie_band_delta),
        "max_boxes_per_image": int(max_boxes_per_image) if max_boxes_per_image else None,
        "total_boxes": total_boxes,
        "scene_summaries": scene_summaries,
    }
    save_metrics_summary(output_dir / "summary.json", summary)
    return summary
