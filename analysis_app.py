from __future__ import annotations

import copy
import hashlib
import json
import os
import queue
import re
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
import tkinter as tk
import yaml
from PIL import Image, ImageTk
from rasterio.windows import Window
from tkinter import filedialog, messagebox, ttk

from mineral_yolo.config import load_config, resolve_path
from mineral_yolo.ensemble import run_ensemble_prediction, run_prediction_directory_ensemble
from mineral_yolo.faster_rcnn import predict_faster_rcnn
from mineral_yolo.gold_box_classifier import (
    apply_gold_box_classifier_gating,
    apply_gold_box_classifier_tieband_gating,
    score_gold_box_classifier,
)
from mineral_yolo.gold_meta_classifier import (
    apply_gold_meta_classifier_gating,
    score_gold_meta_classifier,
)
from mineral_yolo.predict import run_prediction
from mineral_yolo.preprocess import (
    _cloud_stats_from_array,
    build_feature_stack,
    export_rgb_preview,
    save_feature_stack,
    tile_feature_array,
    tile_feature_stack,
)
from mineral_yolo.sentinel2 import export_safe_stack
from mineral_yolo.tile_classifier import gate_detector_predictions_with_scores, predict_tile_classifier_source


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
APP_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "analysis_app"
PERSISTENT_CACHE_ROOT = APP_OUTPUT_ROOT / "_persistent_cache"
TILE_RE = re.compile(r"^tile_r(?P<row>\d+)_c(?P<col>\d+)$")
PREFIXED_TILE_RE = re.compile(r"^(?P<scene>.+?)__(?P<tile>tile_r\d+_c\d+)$")
MIN_DISPLAY_CONFIDENCE = 0.50


@dataclass
class ModelProfile:
    slug: str
    display_name: str
    kind: str
    config_path: Path
    weights: list[Path]
    secondary_config_path: Path | None = None
    secondary_weights: list[Path] | None = None
    secondary_conf: float | None = None
    secondary_imgsz: int | None = None
    secondary_augment: bool = False
    conf: float | None = None
    imgsz: int | None = None
    augment: bool = False
    ensemble_iou: float = 0.5
    min_votes: int = 1
    component_keys: tuple[str, ...] = ()
    gating_classifier_config: Path | None = None
    gating_classifier_run_dir: Path | None = None
    gating_tile_threshold: float | None = None
    box_classifier_run_dir: Path | None = None
    box_score_threshold: float | None = None
    max_boxes_per_image: int | None = None
    bbox_shrink_factor: float | None = None
    meta_classifier_run_dir: Path | None = None
    meta_probability_threshold: float | None = None
    meta_tie_band_delta: float | None = None


@dataclass
class ProfileRunResult:
    profile: ModelProfile
    config_path: Path | None
    output_dir: Path | None
    source_dir: Path
    prediction_dir: Path
    label_dir: Path
    detection_count: int
    cloud_summary: dict[str, Any] | None = None
    skipped_scene: bool = False


@dataclass
class AnalysisSession:
    session_dir: Path
    input_mode: str
    input_path: Path
    original_dir: Path
    original_stack_path: Path | None
    original_stack_lookup: dict[str, Path]
    profiles: dict[str, ProfileRunResult]
    tile_names: list[str]
    source_dirs: dict[str, Path]
    timings: list[dict[str, Any]]


ANALYSIS_MODE_PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "display_name": "Быстрый анализ",
        "description": "Одна лучшая калиброванная YOLO: минимум времени ожидания.",
        "profiles": ("calibrated",),
    },
    "accurate": {
        "display_name": "Точный анализ",
        "description": "Гибридный ансамбль YOLO + Faster R-CNN MobileNet: лучшее соотношение качества и скорости.",
        "profiles": ("hybrid_mobile",),
    },
    "custom": {
        "display_name": "Пользовательский",
        "description": "Ручной выбор моделей для сравнения.",
        "profiles": (),
    },
    "gold_strict": {
        "display_name": "Gold strict",
        "description": "Strict gold mode: meta-classifier over broad detections with максимально чистой фильтрацией.",
        "profiles": ("gold_strict",),
    },
    "gold_broad": {
        "display_name": "Gold broad",
        "description": "Broad gold mode: максимальная полнота поиска по финальной gold-модели (blind-test 33/33).",
        "profiles": ("gold_broad_main",),
    },
}


PROFILE_LIBRARY: dict[str, ModelProfile] = {
"baseline": ModelProfile(
        slug="baseline",
        display_name="Базовая Россия",
        kind="single",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_25scenes_balanced_current.yaml",
        weights=[PROJECT_ROOT / "outputs" / "russia_review_combined_25scenes_balanced_current" / "runs" / "train2" / "weights" / "best.pt"],
        conf=0.25,
        imgsz=640,
    ),
    "calibrated": ModelProfile(
        slug="calibrated",
        display_name="Калиброванная Россия",
        kind="single",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_25scenes_balanced_current_calibrated.yaml",
        weights=[PROJECT_ROOT / "outputs" / "russia_review_combined_25scenes_balanced_current" / "runs" / "train2" / "weights" / "best.pt"],
        conf=0.491,
        imgsz=640,
        augment=False,
    ),
    "faster_rcnn": ModelProfile(
        slug="faster_rcnn",
        display_name="Faster R-CNN (ResNet50)",
        kind="faster_rcnn",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_21scenes_calibrated.yaml",
        weights=[
            PROJECT_ROOT
            / "outputs"
            / "russia_review_combined_21scenes_balanced"
            / "runs"
            / "faster_rcnn_resnet50_main"
            / "best_faster_rcnn.pt"
        ],
        conf=0.2,
        imgsz=640,
    ),
    "faster_rcnn_mobile": ModelProfile(
        slug="faster_rcnn_mobile",
        display_name="Faster R-CNN (MobileNet)",
        kind="faster_rcnn",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_25scenes_balanced_current_calibrated.yaml",
        weights=[
            PROJECT_ROOT
            / "outputs"
            / "russia_review_combined_25scenes_balanced_current"
            / "runs"
            / "faster_rcnn_mobile_current_20260423"
            / "best_faster_rcnn.pt"
        ],
        conf=0.6,
        imgsz=640,
    ),
    "hybrid": ModelProfile(
        slug="hybrid",
        display_name="Гибридный ансамбль (YOLO + Faster R-CNN ResNet50)",
        kind="hybrid",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_21scenes_calibrated.yaml",
        weights=[],
        conf=0.8,
        imgsz=640,
        ensemble_iou=0.5,
        min_votes=1,
        component_keys=("calibrated", "faster_rcnn"),
    ),
    "hybrid_mobile": ModelProfile(
        slug="hybrid_mobile",
        display_name="Гибридный ансамбль (YOLO + Faster R-CNN MobileNet)",
        kind="hybrid",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_25scenes_balanced_current_calibrated.yaml",
        weights=[],
        conf=0.7,
        imgsz=640,
        ensemble_iou=0.3,
        min_votes=2,
        component_keys=("calibrated", "faster_rcnn_mobile"),
    ),
"lit_veg": ModelProfile(
        slug="lit_veg",
        display_name="Литературная vegetation",
        kind="single",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_25scenes_balanced_lit_veg.yaml",
        weights=[PROJECT_ROOT / "outputs" / "russia_review_combined_25scenes_balanced_lit_veg" / "runs" / "train" / "weights" / "best.pt"],
        conf=0.25,
        imgsz=640,
    ),
    "ensemble": ModelProfile(
        slug="ensemble",
        display_name="Строгий ансамбль",
        kind="ensemble",
        config_path=PROJECT_ROOT / "configs" / "russia_review_combined_21scenes_ensemble.yaml",
        weights=[
            PROJECT_ROOT / "outputs" / "russia_review_combined_21scenes_balanced" / "runs" / "train" / "weights" / "best.pt",
            PROJECT_ROOT / "outputs" / "russia_review_combined_18scenes_balanced" / "runs" / "train" / "weights" / "best.pt",
        ],
        conf=0.8,
        imgsz=640,
        ensemble_iou=0.5,
        min_votes=2,
    ),
    "gold_strict": ModelProfile(
        slug="gold_strict",
        display_name="Золото (строгий режим)",
        kind="gold_meta_strict",
        config_path=PROJECT_ROOT / "configs" / "gold_review_b1800_full_central61.yaml",
        weights=[PROJECT_ROOT / "outputs" / "gold_review_b1800_fulltrain_v4" / "runs" / "train" / "weights" / "best.pt"],
        conf=0.01,
        imgsz=640,
        box_classifier_run_dir=PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "efficientnet_b0_full13_c0p01",
        meta_classifier_run_dir=PROJECT_ROOT / "outputs" / "gold_meta_classifier_runs" / "hgb_full13_v1",
        meta_probability_threshold=0.999,
        meta_tie_band_delta=0.0,
        max_boxes_per_image=1,
        bbox_shrink_factor=1.0,
    ),
    "gold_broad_v4": ModelProfile(
        slug="gold_broad_v4",
        display_name="Золото (поиск, broad v4)",
        kind="single",
        config_path=PROJECT_ROOT / "configs" / "gold_review_b1800_full_central61.yaml",
        weights=[PROJECT_ROOT / "outputs" / "gold_review_b1800_fulltrain_v4" / "runs" / "train" / "weights" / "best.pt"],
        conf=0.01,
        imgsz=640,
    ),
    "gold_broad_main": ModelProfile(
        slug="gold_broad_main",
        display_name="Золото (поиск, broad v4)",
        kind="single",
        config_path=PROJECT_ROOT / "configs" / "gold_review_b1800_full_central61.yaml",
        weights=[PROJECT_ROOT / "outputs" / "gold_review_b1800_fulltrain_v4" / "runs" / "train" / "weights" / "best.pt"],
        conf=0.01,
        imgsz=640,
    ),
}


class TimedLogger:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.events: list[dict[str, Any]] = []

    def log(self, message: str) -> None:
        self.callback(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

    def record(self, label: str, duration_s: float, ok: bool, details: dict[str, Any] | None = None) -> None:
        item = {
            "label": label,
            "duration_s": round(duration_s, 3),
            "ok": ok,
        }
        if details:
            item["details"] = details
        self.events.append(item)

    def step(self, label: str):
        return _TimedStep(self, label)


class _TimedStep:
    def __init__(self, logger: TimedLogger, label: str) -> None:
        self.logger = logger
        self.label = label
        self.started_at = 0.0

    def __enter__(self):
        self.started_at = time.perf_counter()
        self.logger.log(f"{self.label} — старт")
        return self

    def __exit__(self, exc_type, exc, tb):
        duration = time.perf_counter() - self.started_at
        self.logger.record(self.label, duration, exc is None)
        if exc is None:
            self.logger.log(f"{self.label} — готово за {duration:.1f} с")
        else:
            self.logger.log(f"{self.label} — ошибка через {duration:.1f} с: {exc}")
        return False


def _is_safe_dir(path: Path) -> bool:
    return path.suffix.upper() == ".SAFE" or (path / "GRANULE").exists()


def _discover_input_mode(path: Path) -> tuple[str, Path]:
    if _is_safe_dir(path):
        return "safe", path

    safe_children = sorted(child for child in path.iterdir() if child.is_dir() and _is_safe_dir(child))
    if len(safe_children) == 1:
        return "safe", safe_children[0]

    raster_exts = {".tif", ".tiff"}
    image_exts = {".png", ".jpg", ".jpeg", ".bmp"}
    raster_files = [child for child in path.iterdir() if child.is_file() and child.suffix.lower() in raster_exts]
    images = [child for child in path.iterdir() if child.is_file() and child.suffix.lower() in image_exts]
    if images:
        return "image_folder", path
    if raster_files:
        return "raster_folder", path

    raise ValueError("Не удалось определить тип входных данных. Выберите папку с Sentinel-2 .SAFE или папку с изображениями.")


def _tile_name_key(path: Path) -> str:
    return path.stem


def _parse_tile_offsets(stem: str) -> tuple[int, int]:
    candidate = stem
    prefixed = PREFIXED_TILE_RE.match(stem)
    if prefixed:
        candidate = prefixed.group("tile")
    match = TILE_RE.match(candidate)
    if not match:
        raise ValueError(f"Неожиданный формат тайла: {stem}")
    return int(match.group("row")), int(match.group("col"))


def _scene_name_from_prefixed_tile(stem: str) -> str | None:
    match = PREFIXED_TILE_RE.match(stem)
    if not match:
        return None
    return match.group("scene")


def _normalize_uint8(arr: np.ndarray) -> np.ndarray:
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    lo, hi = np.percentile(valid, [2, 98])
    if hi <= lo:
        hi = lo + 1e-6
    stretched = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (stretched * 255).astype(np.uint8)


def _find_image_by_stem(directory: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        candidate = directory / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _count_detections(label_dir: Path) -> int:
    count = 0
    for txt in label_dir.glob("*.txt"):
        for line in txt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                count += 1
    return count


def _filter_yolo_labels_by_conf(label_dir: Path, min_confidence: float) -> int:
    """Remove weak predicted boxes before UI display and reporting."""
    removed = 0
    if not label_dir.exists():
        return removed
    for label_path in sorted(label_dir.glob("*.txt")):
        kept_lines: list[str] = []
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                score = float(parts[5]) if len(parts) >= 6 else 1.0
            except ValueError:
                removed += 1
                continue
            if score >= min_confidence:
                kept_lines.append(line)
            else:
                removed += 1
        label_path.write_text("\n".join(kept_lines), encoding="utf-8")
    return removed


def _copy_prefixed_files(source_dir: Path, target_dir: Path, prefix: str, suffixes: set[str]) -> list[str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    copied_names: list[str] = []
    for path in sorted(source_dir.glob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        new_name = f"{prefix}__{path.name}"
        _link_or_copy(path, target_dir / new_name)
        copied_names.append(new_name)
    return copied_names


def _copy_matching_files(source_dir: Path, target_dir: Path, suffixes: set[str]) -> list[str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    copied_names: list[str] = []
    for path in sorted(source_dir.glob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        _link_or_copy(path, target_dir / path.name)
        copied_names.append(path.name)
    return copied_names


def _link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _shrink_yolo_labels_in_dir(label_dir: Path, shrink_factor: float) -> int:
    if shrink_factor <= 0 or shrink_factor >= 1:
        return 0
    rewritten = 0
    for label_path in sorted(label_dir.glob("*.txt")):
        new_lines: list[str] = []
        changed = False
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                new_lines.append(raw_line)
                continue
            try:
                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError:
                new_lines.append(raw_line)
                continue
            bw = max(1e-6, min(1.0, bw * shrink_factor))
            bh = max(1e-6, min(1.0, bh * shrink_factor))
            rebuilt = [parts[0], f"{xc:.6f}", f"{yc:.6f}", f"{bw:.6f}", f"{bh:.6f}", *parts[5:]]
            new_lines.append(" ".join(rebuilt))
            changed = True
        if changed:
            label_path.write_text("\n".join(new_lines), encoding="utf-8")
            rewritten += 1
    return rewritten


def _load_gold_strict_precomputed_index() -> dict[str, Any] | None:
    candidate_paths = [
        PROJECT_ROOT
        / "outputs"
        / "gold_meta_classifier_runs"
        / "hgb_full13_v1"
        / "gating_search"
        / "summary.json",
        PROJECT_ROOT
        / "outputs"
        / "gold_box_classifier_runs"
        / "efficientnet_b0_full13_c0p01_tieband"
        / "summary.json",
        PROJECT_ROOT
        / "outputs"
        / "gold_box_classifier_runs"
        / "efficientnet_b0_full13_c0p01"
        / "gating_search"
        / "summary.json",
        PROJECT_ROOT
        / "outputs"
        / "gold_box_classifier_runs"
        / "resnet18_p030_targeted_gating_v1"
        / "summary.json",
        PROJECT_ROOT
        / "outputs"
        / "gold_box_classifier_runs"
        / "resnet18_p030_gating"
        / "summary.json",
    ]
    available_paths = [path for path in candidate_paths if path.exists()]
    if not available_paths:
        return None
    source_summary_candidates = [
        PROJECT_ROOT
        / "outputs"
        / "gold_multidate_review_b1800_v4_full13_c0p01"
        / "summary.json",
        PROJECT_ROOT
        / "outputs"
        / "gold_multidate_review_b1800_v4_full13_c0p002"
        / "summary.json",
        PROJECT_ROOT
        / "outputs"
        / "gold_multidate_review_dpca_ensemble_v2"
        / "summary.json"
    ]
    project_to_staging: dict[str, str] = {}
    for source_summary_path in source_summary_candidates:
        if not source_summary_path.exists():
            continue
        source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
        for scene in source_summary.get("scene_results", []):
            project_name = scene.get("project_name")
            staging_dir = scene.get("staging", {}).get("staging_dir")
            if project_name and staging_dir and project_name not in project_to_staging:
                project_to_staging[project_name] = _path_index_key(staging_dir)
    by_staging_dir: dict[str, dict[str, str]] = {}
    by_raster_path: dict[str, dict[str, str]] = {}
    combo_roots: list[str] = []
    loaded_summaries: list[str] = []
    for summary_path in available_paths:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        best_combo = summary.get("best_combo", {})
        combo_name = best_combo.get("combo_name")
        output_dir = Path(summary.get("output_dir", summary_path.parent))
        if not combo_name:
            continue
        combo_root = output_dir / combo_name
        combo_roots.append(str(combo_root))
        loaded_summaries.append(str(summary_path))
        for scene in best_combo.get("scene_summaries", []):
            project_name = scene.get("project_name")
            if not project_name:
                continue
            prediction_dir = combo_root / project_name / "predict"
            label_dir = prediction_dir / "labels"
            if not label_dir.exists():
                continue
            scene_eval = scene.get("scene_evaluation", {})
            staging_dir = (
                scene.get("staging", {}).get("staging_dir")
                or scene_eval.get("staging_dir")
                or project_to_staging.get(project_name)
            )
            if not staging_dir:
                empty_staging_dir = combo_root / project_name / "_empty_staging"
                empty_staging_dir.mkdir(parents=True, exist_ok=True)
                staging_dir = str(empty_staging_dir)
            payload = {
                "project_name": project_name,
                "prediction_dir": str(prediction_dir),
                "label_dir": str(label_dir),
                "staging_dir": staging_dir,
            }
            staging_key = _path_index_key(staging_dir)
            by_staging_dir.setdefault(staging_key, payload)
            raster_path = scene_eval.get("raster_path")
            if raster_path:
                by_raster_path.setdefault(_path_index_key(raster_path), payload)
    return {
        "summary_paths": loaded_summaries,
        "combo_roots": combo_roots,
        "by_staging_dir": by_staging_dir,
        "by_raster_path": by_raster_path,
    }


def _resolve_precomputed_gold_strict_scene(
    source_dir: Path,
    runtime_config: dict[str, Any],
) -> dict[str, str] | None:
    index = _load_gold_strict_precomputed_index()
    if not index:
        return None
    source_key = _path_index_key(source_dir)
    by_staging_dir = index.get("by_staging_dir", {})
    if source_key in by_staging_dir:
        return by_staging_dir[source_key]
    raster_path = resolve_path(runtime_config, runtime_config["data"]["raster_path"])
    if raster_path is not None:
        raster_key = _path_index_key(raster_path)
        by_raster_path = index.get("by_raster_path", {})
        if raster_key in by_raster_path:
            return by_raster_path[raster_key]
    return None


def _path_index_key(path_like: str | Path) -> str:
    return str(Path(path_like).resolve()).replace("/", "\\").lower()


def _stable_signature(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _feature_stack_signature(config: dict[str, Any]) -> str:
    preprocessing = config.get("preprocessing", {})
    return _stable_signature(
        {
            "raster_path": config["data"]["raster_path"],
            "band_map": config["data"].get("raster_band_map", {}),
            "auto_features": preprocessing.get("auto_features", {}),
            "indices": preprocessing.get("indices", []),
            "pca_feature_sets": preprocessing.get("pca_feature_sets", []),
            "compute_pca": preprocessing.get("compute_pca", False),
            "pca_components": preprocessing.get("pca_components", 0),
            "cloud_mask": preprocessing.get("cloud_mask", {}),
        }
    )


def _prune_runtime_config_for_inference(runtime_config: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(runtime_config)
    preprocessing = cfg.setdefault("preprocessing", {})
    render_channels = list(preprocessing.get("render_channels", []))
    needed = set(render_channels)

    indices = preprocessing.get("indices", [])
    preprocessing["indices"] = [item for item in indices if item.get("name") in needed]

    pca_feature_sets = preprocessing.get("pca_feature_sets", [])
    kept_pca = []
    for item in pca_feature_sets:
        prefix = item.get("prefix")
        if prefix and any(channel == prefix or channel.startswith(f"{prefix}_") for channel in render_channels):
            kept_pca.append(item)
    preprocessing["pca_feature_sets"] = kept_pca
    return cfg


def _tile_signature(config: dict[str, Any], feature_signature: str) -> str:
    preprocessing = config.get("preprocessing", {})
    return _stable_signature(
        {
            "feature_signature": feature_signature,
            "tile_size": preprocessing.get("tile_size"),
            "stride": preprocessing.get("stride"),
            "nodata_threshold": preprocessing.get("nodata_threshold"),
            "normalize_to_uint8": preprocessing.get("normalize_to_uint8"),
            "normalization_sample_stride": preprocessing.get("normalization_sample_stride", 1),
            "png_compression": preprocessing.get("png_compression", 3),
            "render_channels": preprocessing.get("render_channels", []),
            "cloud_mask": preprocessing.get("cloud_mask", {}),
        }
    )


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _input_cache_key(path: Path, mode: str) -> str:
    stat = path.stat()
    payload = {
        "mode": mode,
        "path": str(path.resolve()),
        "mtime_ns": stat.st_mtime_ns,
        "size": getattr(stat, "st_size", 0),
    }
    return _short_hash(_stable_signature(payload))


def _make_runtime_config(base_config_path: Path, output_dir: Path, raster_path: Path) -> tuple[dict[str, Any], Path]:
    config = load_config(base_config_path)
    runtime = copy.deepcopy(config)
    runtime["project"]["output_dir"] = str(output_dir)
    runtime["data"]["raster_path"] = str(raster_path)

    preprocessing = runtime.setdefault("preprocessing", {})
    preprocessing["export_preview_rgb"] = False
    preprocessing.setdefault("normalization_sample_stride", 4)
    preprocessing.setdefault("png_compression", 1)
    cloud_cfg = preprocessing.setdefault("cloud_mask", {})
    cloud_cfg.setdefault("source_band_name", "scl")
    cloud_cfg.setdefault("feature_name", "scl")
    cloud_cfg.setdefault("exclude_values", [3, 8, 9, 10, 11])
    cloud_cfg.setdefault("max_fraction_per_tile", 0.35)
    cloud_cfg.setdefault("max_fraction_per_scene", 0.8)

    runtime_config_path = output_dir / "runtime_config.yaml"
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime["_config_path"] = str(runtime_config_path)
    runtime["_config_dir"] = str(output_dir)
    with runtime_config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump({k: v for k, v in runtime.items() if not k.startswith("_")}, fh, allow_unicode=True, sort_keys=False)
    return runtime, runtime_config_path


def _build_feature_stack_cached(
    runtime_config: dict[str, Any],
    cache_root: Path,
    cache: dict[str, dict[str, Any]],
    logger: TimedLogger,
) -> tuple[str, dict[str, Any]]:
    signature = _feature_stack_signature(runtime_config)
    if signature in cache:
        logger.log("Переиспользую уже рассчитанный стек признаков.")
        return signature, cache[signature]

    cache_dir = cache_root / f"features_{_short_hash(signature)}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / "feature_cache.json"
    stack_path = cache_dir / "feature_stack.tif"
    preview_path = cache_dir / "preview_rgb.png"

    if metadata_path.exists() and stack_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        entry = {
            "stack_path": stack_path,
            "preview_path": preview_path if preview_path.exists() else None,
            "feature_names": metadata.get("feature_names", []),
            "cloud_summary": metadata.get("cloud_summary"),
            "skipped_scene": metadata.get("skipped_scene", False),
            "cache_dir": cache_dir,
        }
        cache[signature] = entry
        logger.log("Использую сохранённый стек признаков из кэша.")
        return signature, entry

    cached_config = copy.deepcopy(runtime_config)
    cached_config["project"]["output_dir"] = str(cache_dir)

    with logger.step("Расчёт стека признаков"):
        stack, info = build_feature_stack(cached_config)
        stack_path = save_feature_stack(cached_config, stack, info["meta"], info["feature_names"])
        preview_path = export_rgb_preview(cached_config, stack_path)

    cloud_cfg = cached_config.get("preprocessing", {}).get("cloud_mask", {})
    cloud_summary = None
    skipped_scene = False
    if cloud_cfg:
        feature_name = cloud_cfg.get("feature_name", cloud_cfg.get("source_band_name", "scl"))
        excluded_values = [int(v) for v in cloud_cfg.get("exclude_values", [3, 8, 9, 10, 11])]
        if feature_name in info["feature_names"]:
            feature_idx = info["feature_names"].index(feature_name)
            cloud_summary = _cloud_stats_from_array(stack[feature_idx], excluded_values)
            max_scene_fraction = cloud_cfg.get("max_fraction_per_scene")
            if max_scene_fraction is not None and cloud_summary["cloud_fraction"] > float(max_scene_fraction):
                skipped_scene = True

    entry = {
        "stack_path": stack_path,
        "preview_path": preview_path,
        "feature_names": info["feature_names"],
        "cloud_summary": cloud_summary,
        "skipped_scene": skipped_scene,
        "cache_dir": cache_dir,
    }
    if not skipped_scene:
        entry["stack_array"] = stack
        entry["stack_meta"] = info["meta"]
    metadata_path.write_text(
        json.dumps(
            {
                "feature_names": info["feature_names"],
                "cloud_summary": cloud_summary,
                "skipped_scene": skipped_scene,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    cache[signature] = entry
    return signature, entry


def _build_tiles_cached(
    runtime_config: dict[str, Any],
    cache_root: Path,
    feature_signature: str,
    stack_path: Path,
    cache: dict[str, dict[str, Any]],
    logger: TimedLogger,
    feature_entry: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    signature = _tile_signature(runtime_config, feature_signature)
    if signature in cache:
        logger.log("Переиспользую уже подготовленные тайлы.")
        return signature, cache[signature]

    cache_dir = cache_root / f"tiles_{_short_hash(signature)}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / "tile_cache.json"
    source_dir = cache_dir / "tiles" / "images" / "all"

    if metadata_path.exists() and source_dir.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        entry = {
            "cache_dir": cache_dir,
            "source_dir": source_dir,
            "tile_count": int(metadata.get("tile_count", 0)),
        }
        cache[signature] = entry
        logger.log("Использую сохранённые тайлы из кэша.")
        return signature, entry

    cached_config = copy.deepcopy(runtime_config)
    cached_config["project"]["output_dir"] = str(cache_dir)
    with logger.step("Нарезка тайлов"):
        stack_array = feature_entry.get("stack_array") if feature_entry else None
        stack_meta = feature_entry.get("stack_meta") if feature_entry else None
        feature_names = feature_entry.get("feature_names") if feature_entry else None
        if stack_array is not None and stack_meta is not None and feature_names:
            records = tile_feature_array(cached_config, stack_array, stack_meta, feature_names)
            feature_entry.pop("stack_array", None)
            feature_entry.pop("stack_meta", None)
        else:
            records = tile_feature_stack(cached_config, stack_path)

    entry = {
        "cache_dir": cache_dir,
        "source_dir": source_dir,
        "tile_count": len(records),
    }
    metadata_path.write_text(
        json.dumps({"tile_count": len(records)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    cache[signature] = entry
    return signature, entry


def _model_signature(weights: list[Path], profile: ModelProfile, runtime_config: dict[str, Any], source_dir: Path) -> str:
    weight_items = []
    for path in weights:
        stat = path.stat()
        weight_items.append(
            {
                "path": str(path.resolve()),
                "mtime_ns": stat.st_mtime_ns,
                "size": stat.st_size,
            }
        )
    component_items = []
    if profile.component_keys:
        for key in profile.component_keys:
            component = PROFILE_LIBRARY[key]
            component_weights = []
            for path in component.weights:
                stat = path.stat()
                component_weights.append(
                    {
                        "path": str(path.resolve()),
                        "mtime_ns": stat.st_mtime_ns,
                        "size": stat.st_size,
                    }
                )
            component_items.append(
                {
                    "key": key,
                    "kind": component.kind,
                    "weights": component_weights,
                    "conf": component.conf,
                    "imgsz": component.imgsz,
                    "augment": component.augment,
                    "ensemble_iou": component.ensemble_iou,
                    "min_votes": component.min_votes,
                }
            )
    secondary_weight_items = []
    for path in profile.secondary_weights or []:
        stat = path.stat()
        secondary_weight_items.append(
            {
                "path": str(path.resolve()),
                "mtime_ns": stat.st_mtime_ns,
                "size": stat.st_size,
            }
        )
    infer_cfg = runtime_config.get("inference", {})
    train_cfg = runtime_config.get("training", {})
    return _stable_signature(
        {
            "kind": profile.kind,
            "weights": weight_items,
            "secondary_config_path": str(profile.secondary_config_path) if profile.secondary_config_path else None,
            "secondary_weights": secondary_weight_items,
            "secondary_conf": profile.secondary_conf,
            "secondary_imgsz": profile.secondary_imgsz,
            "secondary_augment": profile.secondary_augment,
            "components": component_items,
            "source_dir": str(source_dir.resolve()),
            "conf": float(profile.conf if profile.conf is not None else infer_cfg.get("conf", 0.25)),
            "imgsz": int(profile.imgsz or train_cfg.get("imgsz", 640)),
            "augment": bool(profile.augment or infer_cfg.get("augment", False)),
            "iou": float(infer_cfg.get("iou", 0.45)),
            "ensemble_iou": float(profile.ensemble_iou),
            "min_votes": int(profile.min_votes),
            "gating_classifier_config": str(profile.gating_classifier_config) if profile.gating_classifier_config else None,
            "gating_classifier_run_dir": str(profile.gating_classifier_run_dir) if profile.gating_classifier_run_dir else None,
            "gating_tile_threshold": float(profile.gating_tile_threshold) if profile.gating_tile_threshold is not None else None,
            "box_classifier_run_dir": str(profile.box_classifier_run_dir) if profile.box_classifier_run_dir else None,
            "box_score_threshold": float(profile.box_score_threshold) if profile.box_score_threshold is not None else None,
            "max_boxes_per_image": int(profile.max_boxes_per_image) if profile.max_boxes_per_image else None,
            "bbox_shrink_factor": float(profile.bbox_shrink_factor) if profile.bbox_shrink_factor is not None else None,
            "meta_classifier_run_dir": str(profile.meta_classifier_run_dir) if profile.meta_classifier_run_dir else None,
            "meta_probability_threshold": float(profile.meta_probability_threshold) if profile.meta_probability_threshold is not None else None,
            "meta_tie_band_delta": float(profile.meta_tie_band_delta) if profile.meta_tie_band_delta is not None else None,
            "min_display_confidence": MIN_DISPLAY_CONFIDENCE,
        }
    )


def _prediction_cache_entry(cache_dir: Path, profile: ModelProfile) -> tuple[Path, Path]:
    if profile.kind in {"single", "single_gated", "gold_strict_v2", "gold_meta_strict"}:
        return cache_dir, cache_dir / "labels"
    return cache_dir / "images", cache_dir / "labels"


def _render_prediction_labels_on_images(
    source_dir: Path,
    label_dir: Path,
    output_dir: Path,
    color: tuple[int, int, int] = (0, 255, 255),
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for image_path in sorted(source_dir.glob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                score = float(parts[5]) if len(parts) >= 6 else 1.0
                x1 = int((xc - bw / 2.0) * width)
                y1 = int((yc - bh / 2.0) * height)
                x2 = int((xc + bw / 2.0) * width)
                y2 = int((yc + bh / 2.0) * height)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    image,
                    f"{score:.2f}",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        cv2.imwrite(str(output_dir / image_path.name), image)
        rendered += 1
    return rendered


def _run_prediction_cached(
    runtime_config: dict[str, Any],
    cache_root: Path,
    profile: ModelProfile,
    source_dir: Path,
    logger: TimedLogger,
) -> tuple[Path, Path]:
    signature = _model_signature(profile.weights, profile, runtime_config, source_dir)
    cache_dir = cache_root / f"predict_{profile.slug}_{_short_hash(signature)}"
    summary_path = cache_dir / "summary.json"
    prediction_dir, label_dir = _prediction_cache_entry(cache_dir, profile)

    if summary_path.exists() and prediction_dir.exists() and label_dir.exists():
        logger.log(f"[{profile.display_name}] Использую сохранённый прогноз из кэша.")
        return prediction_dir, label_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_config = copy.deepcopy(runtime_config)
    cached_config["project"]["output_dir"] = str(cache_dir.parent.parent / "_tmp_predict_project")

    if profile.kind == "single":
        with logger.step(f"[{profile.display_name}] Прогноз модели"):
            prediction_summary = run_prediction(
                cached_config,
                source=str(source_dir),
                weights=str(profile.weights[0]),
                conf=profile.conf,
                imgsz=profile.imgsz,
                augment=profile.augment,
                output_project_dir=cache_dir.parent,
                output_name=cache_dir.name,
                exist_ok=True,
            )
        prediction_dir = Path(prediction_summary["prediction_dir"])
        label_dir = prediction_dir / "labels"
    elif profile.kind == "single_gated":
        raw_cache_parent = cache_dir / "_raw_predict"
        with logger.step(f"[{profile.display_name}] Базовый прогноз модели"):
            prediction_summary = run_prediction(
                cached_config,
                source=str(source_dir),
                weights=str(profile.weights[0]),
                conf=profile.conf,
                imgsz=profile.imgsz,
                augment=profile.augment,
                output_project_dir=raw_cache_parent,
                output_name="raw",
                exist_ok=True,
            )
        raw_prediction_dir = Path(prediction_summary["prediction_dir"])
        if profile.gating_classifier_config is None or profile.gating_classifier_run_dir is None:
            raise ValueError("single_gated profile requires classifier config and classifier run dir.")
        with logger.step(f"[{profile.display_name}] Оценка тайлов классификатором"):
            classifier_summary = predict_tile_classifier_source(
                config_path=profile.gating_classifier_config,
                classifier_run_dir=profile.gating_classifier_run_dir,
                source_dir=source_dir,
                output_json=cache_dir / "tile_classifier_scores.json",
            )
        with logger.step(f"[{profile.display_name}] Строгая фильтрация детекций"):
            gate_detector_predictions_with_scores(
                detector_prediction_dir=raw_prediction_dir,
                image_scores=classifier_summary["probs"],
                tile_threshold=float(profile.gating_tile_threshold or 0.0),
                detection_conf_threshold=float(profile.conf or 0.0),
                max_boxes_per_image=profile.max_boxes_per_image,
                output_dir=cache_dir,
            )
        for image_path in raw_prediction_dir.glob("*.*"):
            if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                shutil.copy2(image_path, cache_dir / image_path.name)
        prediction_dir = cache_dir
        label_dir = cache_dir / "labels"
    elif profile.kind == "gold_meta_strict":
        if profile.meta_classifier_run_dir is None or profile.box_classifier_run_dir is None:
            raise ValueError("gold_meta_strict profile requires box-classifier and meta-classifier settings.")

        precomputed_scene = _resolve_precomputed_gold_strict_scene(source_dir, runtime_config)
        if precomputed_scene is not None:
            with logger.step(f"[{profile.display_name}] РСЃРїРѕР»СЊР·СѓСЋ РіРѕС‚РѕРІС‹Р№ СЃС‚СЂРѕРіРёР№ gold-РїСЂРѕРіРЅРѕР·"):
                final_label_dir = cache_dir / "labels"
                copied = _copy_matching_files(
                    Path(precomputed_scene["label_dir"]),
                    final_label_dir,
                    {".txt"},
                )
                if profile.bbox_shrink_factor is not None:
                    _shrink_yolo_labels_in_dir(final_label_dir, float(profile.bbox_shrink_factor))
                removed = _filter_yolo_labels_by_conf(final_label_dir, MIN_DISPLAY_CONFIDENCE)
                if removed:
                    logger.log(
                        f"[{profile.display_name}] Скрыто слабых детекций с confidence < {MIN_DISPLAY_CONFIDENCE:.2f}: {removed}"
                    )
                _render_prediction_labels_on_images(source_dir, final_label_dir, cache_dir)
                logger.log(
                    f"[{profile.display_name}] РџРѕРґС…РІР°С‚РёР» {len(copied)} label-С„Р°Р№Р»РѕРІ РёР· РіРѕС‚РѕРІРѕРіРѕ strict gold cache."
                )
            prediction_dir = cache_dir
            label_dir = cache_dir / "labels"
            summary_path.write_text(
                json.dumps(
                    {
                        "profile": profile.slug,
                        "prediction_dir": str(prediction_dir),
                        "label_dir": str(label_dir),
                        "source": "precomputed_gold_strict",
                        "project_name": precomputed_scene["project_name"],
                        "min_display_confidence": MIN_DISPLAY_CONFIDENCE,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return prediction_dir, label_dir

        with logger.step(f"[{profile.display_name}] Broad gold model"):
            broad_summary = run_prediction(
                cached_config,
                source=str(source_dir),
                weights=str(profile.weights[0]),
                conf=profile.conf,
                imgsz=profile.imgsz,
                augment=profile.augment,
                output_project_dir=cache_dir / "_broad_predict",
                output_name="broad",
                exist_ok=True,
            )
        broad_prediction_dir = Path(broad_summary["prediction_dir"])

        runtime_scene_name = "gold_meta_runtime_scene"
        runtime_multidate_summary = {
            "scene_results": [
                {
                    "config_path": str(Path(runtime_config["_config_path"])),
                    "project_name": runtime_scene_name,
                    "staging": {"staging_dir": str(source_dir)},
                    "prediction": {
                        "prediction_dir": str(broad_prediction_dir),
                    },
                }
            ]
        }
        runtime_multidate_summary_path = cache_dir / "runtime_multidate_summary.json"
        runtime_multidate_summary_path.write_text(
            json.dumps(runtime_multidate_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        with logger.step(f"[{profile.display_name}] Box-verifier scoring"):
            box_score_summary = score_gold_box_classifier(
                multidate_summary_path=runtime_multidate_summary_path,
                classifier_run_dir=profile.box_classifier_run_dir,
                output_json=cache_dir / "box_classifier_scores.json",
            )
        with logger.step(f"[{profile.display_name}] Meta-classifier scoring"):
            meta_score_summary = score_gold_meta_classifier(
                score_summary_path=box_score_summary["output_json"],
                classifier_run_dir=profile.meta_classifier_run_dir,
                output_json=cache_dir / "meta_scores.json",
            )
        with logger.step(f"[{profile.display_name}] Strict filtering"):
            gate_root = cache_dir / "_meta_gate"
            apply_gold_meta_classifier_gating(
                meta_score_summary_path=meta_score_summary["output_json"],
                output_dir=gate_root,
                probability_threshold=float(profile.meta_probability_threshold or 0.999),
                tie_band_delta=float(profile.meta_tie_band_delta or 0.0),
                max_boxes_per_image=profile.max_boxes_per_image,
            )
            gated_scene_dir = gate_root / runtime_scene_name / "predict"
            final_label_dir = cache_dir / "labels"
            final_label_dir.mkdir(parents=True, exist_ok=True)
            for label_path in (gated_scene_dir / "labels").glob("*.txt"):
                shutil.copy2(label_path, final_label_dir / label_path.name)
            if profile.bbox_shrink_factor is not None:
                _shrink_yolo_labels_in_dir(final_label_dir, float(profile.bbox_shrink_factor))
        _render_prediction_labels_on_images(source_dir, cache_dir / "labels", cache_dir)
        prediction_dir = cache_dir
        label_dir = cache_dir / "labels"
    elif profile.kind == "gold_strict_v2":
        if (
            profile.secondary_config_path is None
            or not profile.secondary_weights
            or profile.box_classifier_run_dir is None
        ):
            raise ValueError("gold_strict_v2 profile requires secondary model and box-classifier settings.")

        precomputed_scene = _resolve_precomputed_gold_strict_scene(source_dir, runtime_config)
        if precomputed_scene is not None:
            with logger.step(f"[{profile.display_name}] Использую готовый строгий gold-прогноз"):
                final_label_dir = cache_dir / "labels"
                copied = _copy_matching_files(
                    Path(precomputed_scene["label_dir"]),
                    final_label_dir,
                    {".txt"},
                )
                if profile.bbox_shrink_factor is not None:
                    _shrink_yolo_labels_in_dir(final_label_dir, float(profile.bbox_shrink_factor))
                removed = _filter_yolo_labels_by_conf(final_label_dir, MIN_DISPLAY_CONFIDENCE)
                if removed:
                    logger.log(
                        f"[{profile.display_name}] Скрыто слабых детекций с confidence < {MIN_DISPLAY_CONFIDENCE:.2f}: {removed}"
                    )
                _render_prediction_labels_on_images(source_dir, final_label_dir, cache_dir)
                logger.log(
                    f"[{profile.display_name}] Подхватил {len(copied)} label-файлов из готового strict gold cache."
                )
            prediction_dir = cache_dir
            label_dir = cache_dir / "labels"
            summary_path.write_text(
                json.dumps(
                    {
                        "profile": profile.slug,
                        "prediction_dir": str(prediction_dir),
                        "label_dir": str(label_dir),
                        "source": "precomputed_gold_strict",
                        "project_name": precomputed_scene["project_name"],
                        "min_display_confidence": MIN_DISPLAY_CONFIDENCE,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return prediction_dir, label_dir

        review_cache_parent = cache_dir / "_review_predict"
        with logger.step(f"[{profile.display_name}] Review model"):
            review_summary = run_prediction(
                cached_config,
                source=str(source_dir),
                weights=str(profile.weights[0]),
                conf=profile.secondary_conf if profile.secondary_conf is not None else 0.002,
                imgsz=profile.imgsz,
                augment=profile.augment,
                output_project_dir=review_cache_parent,
                output_name="review",
                exist_ok=True,
            )
        review_prediction_dir = Path(review_summary["prediction_dir"])

        resolved_raster_path = resolve_path(runtime_config, runtime_config["data"]["raster_path"])
        if resolved_raster_path is None:
            raise ValueError("gold_strict_v2 requires data.raster_path in config.")
        dpca_runtime, _ = _make_runtime_config(
            profile.secondary_config_path,
            cache_dir / "_dpca_runtime",
            resolved_raster_path,
        )
        dpca_runtime = _prune_runtime_config_for_inference(dpca_runtime)
        dpca_feature_signature, dpca_feature_entry = _build_feature_stack_cached(
            dpca_runtime,
            cache_root,
            {},
            logger,
        )
        if dpca_feature_entry.get("skipped_scene"):
            raise ValueError("DPCA scene was skipped by cloud mask; gold_strict_v2 cannot continue.")
        _, dpca_tile_entry = _build_tiles_cached(
            dpca_runtime,
            cache_root,
            dpca_feature_signature,
            dpca_feature_entry["stack_path"],
            {},
            logger,
            dpca_feature_entry,
        )
        dpca_source_dir = dpca_tile_entry["source_dir"]
        dpca_cache_parent = cache_dir / "_dpca_predict"
        with logger.step(f"[{profile.display_name}] DPCA model"):
            dpca_summary = run_prediction(
                dpca_runtime,
                source=str(dpca_source_dir),
                weights=str(profile.secondary_weights[0]),
                conf=profile.secondary_conf,
                imgsz=profile.secondary_imgsz or profile.imgsz,
                augment=profile.secondary_augment,
                output_project_dir=dpca_cache_parent,
                output_name="dpca",
                exist_ok=True,
            )
        dpca_prediction_dir = Path(dpca_summary["prediction_dir"])

        ensemble_dir = cache_dir / "_ensemble"
        with logger.step(f"[{profile.display_name}] Ensemble merge"):
            run_prediction_directory_ensemble(
                image_dir=source_dir,
                prediction_dirs=[review_prediction_dir / "labels", dpca_prediction_dir / "labels"],
                output_dir=ensemble_dir,
                ensemble_iou=profile.ensemble_iou,
                min_votes=2,
                confidence_threshold=float(profile.conf or 0.0),
            )
        runtime_scene_name = "gold_strict_runtime_scene"
        runtime_multidate_summary = {
            "scene_results": [
                {
                    "config_path": str(Path(runtime_config["_config_path"])),
                    "project_name": runtime_scene_name,
                    "staging": {"staging_dir": str(source_dir)},
                    "prediction": {
                        "prediction_dir": str(ensemble_dir),
                        "source": str(source_dir),
                    },
                }
            ]
        }
        runtime_multidate_summary_path = cache_dir / "runtime_multidate_summary.json"
        runtime_multidate_summary_path.write_text(
            json.dumps(runtime_multidate_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with logger.step(f"[{profile.display_name}] Box classifier"):
            box_score_summary = score_gold_box_classifier(
                multidate_summary_path=runtime_multidate_summary_path,
                classifier_run_dir=profile.box_classifier_run_dir,
                output_json=cache_dir / "box_classifier_scores.json",
            )
        with logger.step(f"[{profile.display_name}] Strict filtering"):
            gate_root = cache_dir / "_box_gate"
            apply_gold_box_classifier_tieband_gating(
                score_summary_path=box_score_summary["output_json"],
                output_dir=gate_root,
                score_threshold=float(profile.box_score_threshold or 0.75),
                tie_band_delta=0.0002,
                max_boxes_per_image=profile.max_boxes_per_image,
            )
            gated_scene_dir = gate_root / runtime_scene_name / "predict"
            final_label_dir = cache_dir / "labels"
            final_label_dir.mkdir(parents=True, exist_ok=True)
            for label_path in (gated_scene_dir / "labels").glob("*.txt"):
                shutil.copy2(label_path, final_label_dir / label_path.name)
            if profile.bbox_shrink_factor is not None:
                _shrink_yolo_labels_in_dir(final_label_dir, float(profile.bbox_shrink_factor))
        _render_prediction_labels_on_images(source_dir, cache_dir / "labels", cache_dir)
        prediction_dir = cache_dir
        label_dir = cache_dir / "labels"
    elif profile.kind == "faster_rcnn":
        with logger.step(f"[{profile.display_name}] Прогноз Faster R-CNN"):
            prediction_summary = predict_faster_rcnn(
                cached_config,
                weights_path=profile.weights[0],
                source_dir=source_dir,
                output_dir=cache_dir,
                score_threshold=float(profile.conf or 0.5),
            )
        prediction_dir = Path(prediction_summary["output_dir"]) / "images"
        label_dir = Path(prediction_summary["output_dir"]) / "labels"
    elif profile.kind == "hybrid":
        if not profile.component_keys:
            raise ValueError("Hybrid profile requires component_keys.")

        component_results: list[tuple[Path, Path]] = []
        for key in profile.component_keys:
            component_profile = PROFILE_LIBRARY[key]
            logger.log(f"[{profile.display_name}] Подготавливаю компонент: {component_profile.display_name}")
            component_prediction_dir, component_label_dir = _run_prediction_cached(
                runtime_config,
                cache_root,
                component_profile,
                source_dir,
                logger,
            )
            component_results.append((component_prediction_dir, component_label_dir))

        prediction_label_dirs = [label_dir_path for _, label_dir_path in component_results]
        with logger.step(f"[{profile.display_name}] Слияние предсказаний"):
            prediction_summary = run_prediction_directory_ensemble(
                image_dir=source_dir,
                prediction_dirs=prediction_label_dirs,
                output_dir=cache_dir,
                ensemble_iou=profile.ensemble_iou,
                min_votes=profile.min_votes,
                confidence_threshold=float(profile.conf or 0.0),
            )
        prediction_dir = Path(prediction_summary["prediction_dir"]) / "images"
        label_dir = Path(prediction_summary["prediction_dir"]) / "labels"
    else:
        with logger.step(f"[{profile.display_name}] Прогноз ансамбля"):
            prediction_summary = run_ensemble_prediction(
                cached_config,
                weights=[str(path) for path in profile.weights],
                source=str(source_dir),
                conf=profile.conf,
                imgsz=profile.imgsz,
                augment=profile.augment,
                ensemble_iou=profile.ensemble_iou,
                min_votes=profile.min_votes,
                output_dir_override=cache_dir,
        )
        prediction_dir = Path(prediction_summary["prediction_dir"]) / "images"
        label_dir = Path(prediction_summary["prediction_dir"]) / "labels"

    if label_dir.exists():
        removed = _filter_yolo_labels_by_conf(label_dir, MIN_DISPLAY_CONFIDENCE)
        if removed:
            logger.log(
                f"[{profile.display_name}] Скрыто слабых детекций с confidence < {MIN_DISPLAY_CONFIDENCE:.2f}: {removed}"
            )
        _render_prediction_labels_on_images(source_dir, label_dir, prediction_dir)

    summary_path.write_text(
        json.dumps(
            {
                "profile": profile.slug,
                "prediction_dir": str(prediction_dir),
                "label_dir": str(label_dir),
                "min_display_confidence": MIN_DISPLAY_CONFIDENCE,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return prediction_dir, label_dir


def _render_original_tiles_from_stack(stack_path: Path, reference_source_dir: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(stack_path) as ds:
        descriptions = {(ds.descriptions[i - 1] or f"band_{i}").lower(): i for i in range(1, ds.count + 1)}
        required = ["red", "green", "blue"]
        if not all(name in descriptions for name in required):
            raise ValueError("В исходном стеке нет каналов red/green/blue для построения естественного RGB.")

        for tile_path in sorted(reference_source_dir.glob("*.png")):
            row, col = _parse_tile_offsets(tile_path.stem)
            image = cv2.imread(str(tile_path))
            if image is None:
                continue
            tile_h, tile_w = image.shape[:2]
            window = Window(col_off=col, row_off=row, width=tile_w, height=tile_h)
            red = ds.read(descriptions["red"], window=window, boundless=True, fill_value=0).astype(np.float32)
            green = ds.read(descriptions["green"], window=window, boundless=True, fill_value=0).astype(np.float32)
            blue = ds.read(descriptions["blue"], window=window, boundless=True, fill_value=0).astype(np.float32)
            rgb = np.dstack([_normalize_uint8(red), _normalize_uint8(green), _normalize_uint8(blue)])
            cv2.imwrite(str(output_dir / tile_path.name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return output_dir


def _render_single_original_tile_from_stack(stack_path: Path, tile_path: Path, output_path: Path) -> Path | None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(tile_path))
    if image is None:
        return None
    tile_h, tile_w = image.shape[:2]
    row, col = _parse_tile_offsets(tile_path.stem)
    with rasterio.open(stack_path) as ds:
        descriptions = {(ds.descriptions[i - 1] or f"band_{i}").lower(): i for i in range(1, ds.count + 1)}
        required = ["red", "green", "blue"]
        if not all(name in descriptions for name in required):
            return None
        window = Window(col_off=col, row_off=row, width=tile_w, height=tile_h)
        red = ds.read(descriptions["red"], window=window, boundless=True, fill_value=0).astype(np.float32)
        green = ds.read(descriptions["green"], window=window, boundless=True, fill_value=0).astype(np.float32)
        blue = ds.read(descriptions["blue"], window=window, boundless=True, fill_value=0).astype(np.float32)
        rgb = np.dstack([_normalize_uint8(red), _normalize_uint8(green), _normalize_uint8(blue)])
        cv2.imwrite(str(output_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return output_path


def _collect_tile_names(original_dir: Path, profiles: dict[str, ProfileRunResult]) -> list[str]:
    names = set()
    for path in original_dir.glob("*"):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            names.add(path.stem)
    for profile_result in profiles.values():
        for path in profile_result.source_dir.glob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
                names.add(path.stem)
    return sorted(names)


def run_analysis(
    input_path: Path,
    profile_keys: list[str],
    log_callback,
) -> AnalysisSession:
    total_started = time.perf_counter()
    logger = TimedLogger(log_callback)
    mode, resolved_input = _discover_input_mode(input_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session_dir = APP_OUTPUT_ROOT / f"session_{timestamp}"
    session_dir.mkdir(parents=True, exist_ok=True)

    logger.log(f"Режим входа: {mode}")
    logger.log(f"Источник: {resolved_input}")
    logger.log("Обучение не выполняется: используются только готовые веса и режим инференса.")
    logger.log(f"Порог отображения детекций: confidence >= {MIN_DISPLAY_CONFIDENCE:.2f}")

    profiles: dict[str, ProfileRunResult] = {}
    source_dirs: dict[str, Path] = {}
    original_stack_lookup: dict[str, Path] = {}
    cache_key = _input_cache_key(resolved_input, mode)
    cache_root = PERSISTENT_CACHE_ROOT / cache_key
    cache_root.mkdir(parents=True, exist_ok=True)

    if mode == "safe":
        stack_path = cache_root / "raw_stack.tif"
        if stack_path.exists():
            logger.log("Использую сохранённый GeoTIFF из кэша.")
        else:
            with logger.step("Экспорт Sentinel-2 SAFE в многоканальный GeoTIFF"):
                export_safe_stack(resolved_input, stack_path)

        reference_source_dir: Path | None = None
        feature_cache: dict[str, dict[str, Any]] = {}
        tile_cache: dict[str, dict[str, Any]] = {}
        for key in profile_keys:
            profile = PROFILE_LIBRARY[key]
            profile_out = session_dir / profile.slug
            runtime_config, runtime_config_path = _make_runtime_config(profile.config_path, profile_out, stack_path)
            runtime_config = _prune_runtime_config_for_inference(runtime_config)
            feature_signature, feature_entry = _build_feature_stack_cached(
                runtime_config,
                cache_root,
                feature_cache,
                logger,
            )

            if feature_entry.get("skipped_scene"):
                profiles[profile.slug] = ProfileRunResult(
                    profile=profile,
                    config_path=runtime_config_path,
                    output_dir=profile_out,
                    source_dir=feature_entry["cache_dir"],
                    prediction_dir=profile_out,
                    label_dir=profile_out,
                    detection_count=0,
                    cloud_summary=feature_entry.get("cloud_summary"),
                    skipped_scene=True,
                )
                logger.log(f"[{profile.display_name}] Сцена пропущена из-за облачности.")
                continue

            _, tile_entry = _build_tiles_cached(
                runtime_config,
                cache_root,
                feature_signature,
                feature_entry["stack_path"],
                tile_cache,
                logger,
                feature_entry,
            )
            source_dir = tile_entry["source_dir"]
            source_dirs[profile.slug] = source_dir
            if reference_source_dir is None:
                reference_source_dir = source_dir

            prediction_dir, label_dir = _run_prediction_cached(
                runtime_config,
                cache_root,
                profile,
                source_dir,
                logger,
            )

            detection_count = _count_detections(label_dir)
            profiles[profile.slug] = ProfileRunResult(
                profile=profile,
                config_path=runtime_config_path,
                output_dir=profile_out,
                source_dir=source_dir,
                prediction_dir=prediction_dir,
                label_dir=label_dir,
                detection_count=detection_count,
                cloud_summary=feature_entry.get("cloud_summary"),
            )
            logger.log(f"[{profile.display_name}] Готово. Детекций: {detection_count}")

        if reference_source_dir is None:
            raise RuntimeError("Не удалось подготовить тайлы для анализа.")

        original_dir = session_dir / "original_tiles"
        original_dir.mkdir(parents=True, exist_ok=True)

    elif mode == "raster_folder":
        raster_paths = sorted(
            [
                path
                for path in resolved_input.iterdir()
                if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
            ]
        )
        if not raster_paths:
            raise RuntimeError("В выбранной папке не найдены GeoTIFF-сцены для анализа.")

        logger.log(f"Найдено стековых сцен: {len(raster_paths)}")
        original_dir = session_dir / "original_tiles"
        original_dir.mkdir(parents=True, exist_ok=True)

        feature_cache: dict[str, dict[str, Any]] = {}
        tile_cache: dict[str, dict[str, Any]] = {}
        aggregate: dict[str, dict[str, Any]] = {}
        for key in profile_keys:
            profile = PROFILE_LIBRARY[key]
            profile_root = session_dir / profile.slug
            combined_source_dir = profile_root / "all_tiles"
            combined_prediction_dir = profile_root / "predict"
            combined_label_dir = combined_prediction_dir / "labels"
            combined_source_dir.mkdir(parents=True, exist_ok=True)
            combined_prediction_dir.mkdir(parents=True, exist_ok=True)
            combined_label_dir.mkdir(parents=True, exist_ok=True)
            aggregate[profile.slug] = {
                "profile": profile,
                "profile_root": profile_root,
                "combined_source_dir": combined_source_dir,
                "combined_prediction_dir": combined_prediction_dir,
                "combined_label_dir": combined_label_dir,
                "detection_count": 0,
                "skipped_scenes": 0,
                "processed_scenes": 0,
                "config_path": None,
            }

        for raster_path in raster_paths:
            scene_name = raster_path.stem
            logger.log(f"Сцена: {scene_name}")
            for key in profile_keys:
                profile = PROFILE_LIBRARY[key]
                profile_state = aggregate[profile.slug]
                profile_out = profile_state["profile_root"] / scene_name
                runtime_config, runtime_config_path = _make_runtime_config(profile.config_path, profile_out, raster_path)
                runtime_config = _prune_runtime_config_for_inference(runtime_config)
                profile_state["config_path"] = runtime_config_path

                precomputed_scene = None
                if profile.kind in {"gold_strict_v2", "gold_meta_strict"}:
                    precomputed_scene = _resolve_precomputed_gold_strict_scene(Path("."), runtime_config)
                if precomputed_scene and precomputed_scene.get("staging_dir"):
                    source_dir = Path(precomputed_scene["staging_dir"])
                    logger.log(f"[{profile.display_name}] Сцена {scene_name}: использую готовые тайлы и strict gold cache.")
                    original_stack_lookup[scene_name] = raster_path

                    prediction_dir, label_dir = _run_prediction_cached(
                        runtime_config,
                        cache_root,
                        profile,
                        source_dir,
                        logger,
                    )

                    _copy_prefixed_files(
                        source_dir,
                        profile_state["combined_source_dir"],
                        scene_name,
                        {".png", ".jpg", ".jpeg", ".bmp"},
                    )
                    _copy_prefixed_files(
                        prediction_dir,
                        profile_state["combined_prediction_dir"],
                        scene_name,
                        {".png", ".jpg", ".jpeg", ".bmp"},
                    )
                    _copy_prefixed_files(
                        label_dir,
                        profile_state["combined_label_dir"],
                        scene_name,
                        {".txt"},
                    )
                    profile_state["processed_scenes"] += 1
                    continue

                feature_signature, feature_entry = _build_feature_stack_cached(
                    runtime_config,
                    cache_root,
                    feature_cache,
                    logger,
                )

                if feature_entry.get("skipped_scene"):
                    profile_state["skipped_scenes"] += 1
                    logger.log(f"[{profile.display_name}] Сцена {scene_name} пропущена из-за облачности.")
                    continue

                _, tile_entry = _build_tiles_cached(
                    runtime_config,
                    cache_root,
                    feature_signature,
                    feature_entry["stack_path"],
                    tile_cache,
                    logger,
                    feature_entry,
                )
                source_dir = tile_entry["source_dir"]
                original_stack_lookup[scene_name] = raster_path

                prediction_dir, label_dir = _run_prediction_cached(
                    runtime_config,
                    cache_root,
                    profile,
                    source_dir,
                    logger,
                )

                _copy_prefixed_files(
                    source_dir,
                    profile_state["combined_source_dir"],
                    scene_name,
                    {".png", ".jpg", ".jpeg", ".bmp"},
                )
                _copy_prefixed_files(
                    prediction_dir,
                    profile_state["combined_prediction_dir"],
                    scene_name,
                    {".png", ".jpg", ".jpeg", ".bmp"},
                )
                _copy_prefixed_files(
                    label_dir,
                    profile_state["combined_label_dir"],
                    scene_name,
                    {".txt"},
                )
                profile_state["processed_scenes"] += 1

        for key in profile_keys:
            profile = PROFILE_LIBRARY[key]
            profile_state = aggregate[profile.slug]
            detection_count = _count_detections(profile_state["combined_label_dir"])
            profile_state["detection_count"] = detection_count
            profiles[profile.slug] = ProfileRunResult(
                profile=profile,
                config_path=profile_state["config_path"],
                output_dir=profile_state["profile_root"],
                source_dir=profile_state["combined_source_dir"],
                prediction_dir=profile_state["combined_prediction_dir"],
                label_dir=profile_state["combined_label_dir"],
                detection_count=detection_count,
                cloud_summary={
                    "processed_scenes": profile_state["processed_scenes"],
                    "skipped_scenes": profile_state["skipped_scenes"],
                },
                skipped_scene=profile_state["processed_scenes"] == 0,
            )
            source_dirs[profile.slug] = profile_state["combined_source_dir"]
            logger.log(
                f"[{profile.display_name}] Завершено по {profile_state['processed_scenes']} сценам. "
                f"Пропущено: {profile_state['skipped_scenes']}. Детекций: {detection_count}"
            )

    else:
        original_dir = resolved_input
        for key in profile_keys:
            profile = PROFILE_LIBRARY[key]
            config = load_config(profile.config_path)
            prediction_dir, label_dir = _run_prediction_cached(
                config,
                cache_root,
                profile,
                resolved_input,
                logger,
            )

            detection_count = _count_detections(label_dir)
            profiles[profile.slug] = ProfileRunResult(
                profile=profile,
                config_path=None,
                output_dir=None,
                source_dir=resolved_input,
                prediction_dir=prediction_dir,
                label_dir=label_dir,
                detection_count=detection_count,
            )
            source_dirs[profile.slug] = resolved_input
            logger.log(f"[{profile.display_name}] Готово. Детекций: {detection_count}")

    tile_names = _collect_tile_names(original_dir, profiles)
    if not tile_names:
        raise RuntimeError("После анализа не найдено ни одного изображения для отображения.")

    summary_path = session_dir / "analysis_summary.json"
    total_duration = time.perf_counter() - total_started
    logger.record("Полный анализ", total_duration, True)
    summary_path.write_text(
        json.dumps(
            {
                "input_mode": mode,
                "input_path": str(resolved_input),
                "total_duration_s": round(total_duration, 3),
                "min_display_confidence": MIN_DISPLAY_CONFIDENCE,
                "timings": logger.events,
                "profiles": {
                    slug: {
                        "display_name": result.profile.display_name,
                        "prediction_dir": str(result.prediction_dir),
                        "label_dir": str(result.label_dir),
                        "detection_count": result.detection_count,
                        "cloud_summary": result.cloud_summary,
                        "skipped_scene": result.skipped_scene,
                    }
                    for slug, result in profiles.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    session = AnalysisSession(
        session_dir=session_dir,
        input_mode=mode,
        input_path=resolved_input,
        original_dir=original_dir,
        original_stack_path=stack_path if mode == "safe" else None,
        original_stack_lookup=original_stack_lookup,
        profiles=profiles,
        tile_names=tile_names,
        source_dirs=source_dirs,
        timings=list(logger.events),
    )
    logger.log(f"Полный анализ завершён за {total_duration:.1f} с")
    return session


def load_display_image(path: Path, max_size: tuple[int, int]) -> ImageTk.PhotoImage | None:
    if not path.exists():
        return None
    if path.suffix.lower() in {".tif", ".tiff"}:
        with rasterio.open(path) as ds:
            data = ds.read()
        if data.ndim == 3 and data.shape[0] >= 3:
            rgb = np.dstack([_normalize_uint8(data[0]), _normalize_uint8(data[1]), _normalize_uint8(data[2])])
        else:
            band = _normalize_uint8(data[0])
            rgb = np.dstack([band, band, band])
        image = Image.fromarray(rgb)
    else:
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(image)


class AnalysisApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Mineral YOLO Analysis App")
        self.geometry("1600x980")
        self.minsize(1300, 850)

        self.path_var = tk.StringVar(value=str(PROJECT_ROOT / "Photos"))
        self.status_var = tk.StringVar(value="Готово к запуску анализа.")
        self.analysis_mode_var = tk.StringVar(value="quick")
        self.analysis_mode_desc_var = tk.StringVar(value=ANALYSIS_MODE_PRESETS["quick"]["description"])
        self.selected_profile_var = tk.StringVar(value="calibrated")
        self.only_detected_var = tk.BooleanVar(value=True)

        self.profile_vars: dict[str, tk.BooleanVar] = {
            key: tk.BooleanVar(value=(key in {"calibrated"}))
            for key in PROFILE_LIBRARY
        }

        self.result_session: AnalysisSession | None = None
        self.result_queue: queue.Queue = queue.Queue()
        self.image_refs: list[ImageTk.PhotoImage] = []

        self._build_ui()
        self.after(250, self._poll_queue)

    def _build_ui(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=12)
        left.grid(row=0, column=0, sticky="nsw")
        left.columnconfigure(0, weight=1)

        right = ttk.Frame(self, padding=12)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        ttk.Label(left, text="Входные данные", font=("Segoe UI", 12, "bold")).grid(row=0, column=0, sticky="w")
        path_frame = ttk.Frame(left)
        path_frame.grid(row=1, column=0, sticky="ew", pady=(8, 12))
        path_frame.columnconfigure(0, weight=1)
        ttk.Entry(path_frame, textvariable=self.path_var, width=48).grid(row=0, column=0, sticky="ew")
        ttk.Button(path_frame, text="Выбрать папку", command=self._choose_folder).grid(row=0, column=1, padx=(8, 0))

        ttk.Label(left, text="Режим анализа", font=("Segoe UI", 12, "bold")).grid(row=2, column=0, sticky="w")
        mode_frame = ttk.Frame(left)
        mode_frame.grid(row=3, column=0, sticky="ew", pady=(6, 8))
        mode_frame.columnconfigure(0, weight=1)
        for idx, (mode_key, meta) in enumerate(ANALYSIS_MODE_PRESETS.items()):
            ttk.Radiobutton(
                mode_frame,
                text=meta["display_name"],
                value=mode_key,
                variable=self.analysis_mode_var,
                command=self._on_analysis_mode_changed,
            ).grid(row=idx, column=0, sticky="w", pady=2)
        ttk.Label(
            left,
            textvariable=self.analysis_mode_desc_var,
            wraplength=360,
            foreground="#4a4a4a",
        ).grid(row=4, column=0, sticky="ew", pady=(0, 10))

        ttk.Label(left, text="Профили моделей", font=("Segoe UI", 12, "bold")).grid(row=5, column=0, sticky="w")
        self.profile_checks_frame = ttk.Frame(left)
        self.profile_checks_frame.grid(row=6, column=0, sticky="ew")
        self.profile_checkbuttons: dict[str, ttk.Checkbutton] = {}
        for idx, (key, profile) in enumerate(PROFILE_LIBRARY.items()):
            checkbox = ttk.Checkbutton(self.profile_checks_frame, text=profile.display_name, variable=self.profile_vars[key])
            checkbox.grid(row=idx, column=0, sticky="w", pady=2)
            self.profile_checkbuttons[key] = checkbox

        ttk.Button(left, text="Запустить анализ", command=self._start_analysis).grid(row=7, column=0, sticky="ew", pady=(14, 6))
        ttk.Checkbutton(left, text="Показывать только тайлы с детекциями", variable=self.only_detected_var, command=self._refresh_tile_list).grid(row=8, column=0, sticky="w")

        ttk.Label(left, text="Найденные тайлы", font=("Segoe UI", 12, "bold")).grid(row=9, column=0, sticky="w", pady=(12, 6))
        self.tile_listbox = tk.Listbox(left, height=24, exportselection=False)
        self.tile_listbox.grid(row=10, column=0, sticky="nsew")
        self.tile_listbox.bind("<<ListboxSelect>>", lambda _event: self._update_preview())
        left.rowconfigure(10, weight=1)

        self.summary_text = tk.Text(left, width=44, height=12, wrap="word")
        self.summary_text.grid(row=11, column=0, sticky="ew", pady=(8, 0))
        self.summary_text.configure(state="disabled")

        ttk.Label(right, text="Результаты анализа", font=("Segoe UI", 13, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(right, textvariable=self.status_var).grid(row=1, column=0, sticky="w", pady=(4, 8))

        image_frame = ttk.Frame(right)
        image_frame.grid(row=2, column=0, sticky="nsew")
        for col in range(3):
            image_frame.columnconfigure(col, weight=1)
        image_frame.rowconfigure(1, weight=1)

        ttk.Label(image_frame, text="Оригинальный снимок", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(image_frame, text="Вход модели", font=("Segoe UI", 11, "bold")).grid(row=0, column=1, sticky="w")
        self.profile_name_label = ttk.Label(image_frame, text="Результат модели", font=("Segoe UI", 11, "bold"))
        self.profile_name_label.grid(row=0, column=2, sticky="w")

        self.original_panel = ttk.Label(image_frame)
        self.original_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        self.input_panel = ttk.Label(image_frame)
        self.input_panel.grid(row=1, column=1, sticky="nsew", padx=(0, 10))
        self.pred_panel = ttk.Label(image_frame)
        self.pred_panel.grid(row=1, column=2, sticky="nsew")

        profile_tabs = ttk.Frame(right)
        profile_tabs.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(profile_tabs, text="Активный профиль:").grid(row=0, column=0, sticky="w")
        values = list(PROFILE_LIBRARY.keys())
        self.profile_combo = ttk.Combobox(
            profile_tabs,
            textvariable=self.selected_profile_var,
            values=values,
            state="readonly",
            width=18,
        )
        self.profile_combo.grid(row=0, column=1, padx=(8, 0))
        self.profile_combo.bind("<<ComboboxSelected>>", lambda _event: self._update_preview())

        ttk.Label(right, text="Лог выполнения", font=("Segoe UI", 12, "bold")).grid(row=4, column=0, sticky="w", pady=(12, 4))
        self.log_widget = tk.Text(right, height=13, wrap="word")
        self.log_widget.grid(row=5, column=0, sticky="nsew")
        right.rowconfigure(5, weight=1)
        self._on_analysis_mode_changed()

    def _choose_folder(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.path_var.get() or str(PROJECT_ROOT))
        if chosen:
            self.path_var.set(chosen)

    def _append_log(self, message: str) -> None:
        self.log_widget.insert("end", f"{message}\n")
        self.log_widget.see("end")

    def _set_profile_selection(self, selected_keys: list[str]) -> None:
        selected_set = set(selected_keys)
        for key, var in self.profile_vars.items():
            var.set(key in selected_set)

    def _on_analysis_mode_changed(self) -> None:
        mode_key = self.analysis_mode_var.get()
        preset = ANALYSIS_MODE_PRESETS[mode_key]
        self.analysis_mode_desc_var.set(preset["description"])
        if mode_key != "custom":
            preset_profiles = list(preset["profiles"])
            self._set_profile_selection(preset_profiles)
            if preset_profiles:
                self.selected_profile_var.set(preset_profiles[0])
        state = "normal" if mode_key == "custom" else "disabled"
        for checkbox in self.profile_checkbuttons.values():
            checkbox.configure(state=state)

    def _resolve_selected_profiles(self) -> list[str]:
        mode_key = self.analysis_mode_var.get()
        if mode_key != "custom":
            return list(ANALYSIS_MODE_PRESETS[mode_key]["profiles"])
        return [key for key, var in self.profile_vars.items() if var.get()]

    def _start_analysis(self) -> None:
        input_path = Path(self.path_var.get().strip())
        if not input_path.exists():
            messagebox.showerror("Ошибка", "Указанная папка не существует.")
            return

        selected = self._resolve_selected_profiles()
        if not selected:
            messagebox.showwarning("Нет профилей", "Выберите хотя бы один профиль модели.")
            return

        mode_title = ANALYSIS_MODE_PRESETS[self.analysis_mode_var.get()]["display_name"]
        self.status_var.set("Идёт анализ готовыми моделями, это может занять несколько минут...")
        self._append_log("=== Новый запуск анализа ===")
        self._append_log(f"Папка: {input_path}")
        self._append_log(f"Режим: {mode_title}")
        self._append_log(f"Профили: {', '.join(PROFILE_LIBRARY[key].display_name for key in selected)}")

        worker = threading.Thread(target=self._run_worker, args=(input_path, selected), daemon=True)
        worker.start()

    def _run_worker(self, input_path: Path, profiles: list[str]) -> None:
        try:
            result = run_analysis(input_path, profiles, lambda msg: self.result_queue.put(("log", msg)))
            self.result_queue.put(("done", result))
        except Exception as exc:  # noqa: BLE001
            self.result_queue.put(("error", str(exc)))

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.result_queue.get_nowait()
                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "done":
                    self.result_session = payload
                    self.status_var.set(f"Готово. Результаты сохранены в {payload.session_dir}")
                    self._append_log(f"Сессия завершена: {payload.session_dir}")
                    self._fill_summary()
                    self._refresh_tile_list()
                elif kind == "error":
                    self.status_var.set("Ошибка анализа.")
                    self._append_log(f"Ошибка: {payload}")
                    messagebox.showerror("Ошибка анализа", str(payload))
        except queue.Empty:
            pass
        self.after(250, self._poll_queue)

    def _fill_summary(self) -> None:
        if self.result_session is None:
            return
        lines = [
            f"Сессия: {self.result_session.session_dir}",
            f"Режим: {self.result_session.input_mode}",
            f"Источник: {self.result_session.input_path}",
            "",
            f"Порог отображения: confidence >= {MIN_DISPLAY_CONFIDENCE:.2f}",
            "",
            "Профили:",
        ]
        for slug, result in self.result_session.profiles.items():
            profile_line = f"- {result.profile.display_name}: детекций {result.detection_count}"
            if result.skipped_scene:
                profile_line += " (сцена пропущена по облачности)"
            lines.append(profile_line)
            if result.cloud_summary:
                lines.append(f"  облачность: {result.cloud_summary.get('cloud_fraction', 0.0):.3f}")
        if self.result_session.timings:
            lines.extend(["", "Время по шагам:"])
            for item in self.result_session.timings[-8:]:
                status = "ok" if item.get("ok") else "err"
                lines.append(f"- {item.get('label')}: {item.get('duration_s', 0):.1f} с ({status})")
        self.summary_text.configure(state="normal")
        self.summary_text.delete("1.0", "end")
        self.summary_text.insert("1.0", "\n".join(lines))
        self.summary_text.configure(state="disabled")

    def _available_tile_names(self) -> list[str]:
        if self.result_session is None:
            return []
        if not self.only_detected_var.get():
            return self.result_session.tile_names

        filtered = []
        for tile_name in self.result_session.tile_names:
            for result in self.result_session.profiles.values():
                label_path = result.label_dir / f"{tile_name}.txt"
                if label_path.exists() and any(line.strip() for line in label_path.read_text(encoding="utf-8").splitlines()):
                    filtered.append(tile_name)
                    break
        return filtered

    def _refresh_tile_list(self) -> None:
        self.tile_listbox.delete(0, "end")
        for tile_name in self._available_tile_names():
            self.tile_listbox.insert("end", tile_name)
        if self.tile_listbox.size() > 0:
            self.tile_listbox.selection_set(0)
            self._update_preview()

    def _update_preview(self) -> None:
        if self.result_session is None:
            return
        selection = self.tile_listbox.curselection()
        if not selection:
            return
        tile_name = self.tile_listbox.get(selection[0])
        profile_key = self.selected_profile_var.get()
        profile_result = self.result_session.profiles.get(profile_key)
        if profile_result is None:
            return

        original_path = _find_image_by_stem(self.result_session.original_dir, tile_name)
        input_path = _find_image_by_stem(profile_result.source_dir, tile_name)
        pred_path = _find_image_by_stem(profile_result.prediction_dir, tile_name)

        if (
            original_path is None
            and self.result_session.original_stack_path is not None
            and input_path is not None
        ):
            original_path = _render_single_original_tile_from_stack(
                self.result_session.original_stack_path,
                input_path,
                self.result_session.original_dir / f"{tile_name}.png",
            )
        elif (
            original_path is None
            and self.result_session.original_stack_lookup
            and input_path is not None
        ):
            scene_name = _scene_name_from_prefixed_tile(tile_name)
            if scene_name and scene_name in self.result_session.original_stack_lookup:
                original_path = _render_single_original_tile_from_stack(
                    self.result_session.original_stack_lookup[scene_name],
                    input_path,
                    self.result_session.original_dir / f"{tile_name}.png",
                )

        self.image_refs = []
        for panel, path in [
            (self.original_panel, original_path),
            (self.input_panel, input_path),
            (self.pred_panel, pred_path),
        ]:
            image = load_display_image(path, (460, 460)) if path else None
            if image is None:
                panel.configure(image="", text="Нет изображения")
            else:
                panel.configure(image=image, text="")
                self.image_refs.append(image)

        self.profile_name_label.configure(text=f"Результат: {profile_result.profile.display_name}")


def main() -> None:
    APP_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    app = AnalysisApp()
    app.mainloop()


if __name__ == "__main__":
    main()
