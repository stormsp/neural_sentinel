from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
import streamlit as st
import yaml
from rasterio.windows import Window

from mineral_yolo.config import load_config, resolve_path


TILE_RE = re.compile(r"^(?P<scene>.+)__tile_r(?P<row>\d+)_c(?P<col>\d+)$")


@dataclass
class TileRecord:
    stem: str
    scene_name: str
    row: int
    col: int
    image_path: Path
    gt_path: Path
    pred_path: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive review viewer for mineral YOLO datasets")
    parser.add_argument("--config", required=True, help="Path to the dataset config")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--prediction-dir", help="Path to run directory with predicted labels")
    parser.add_argument("--configs-dir", help="Directory with scene YAML configs")
    return parser.parse_args()


@st.cache_data(show_spinner=False)
def load_yaml(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@st.cache_data(show_spinner=False)
def discover_scene_configs(config_path: str, configs_dir: str | None = None) -> dict[str, dict[str, Any]]:
    cfg = load_config(config_path)
    root_dir = Path(cfg["_config_dir"])
    target_dir = Path(configs_dir) if configs_dir else root_dir
    mapping: dict[str, dict[str, Any]] = {}
    for yaml_path in sorted(target_dir.glob("*.yaml")):
        try:
            scene_cfg = load_config(yaml_path)
        except Exception:
            continue
        project = scene_cfg.get("project", {})
        scene_name = project.get("name")
        if isinstance(scene_name, str) and scene_name:
            mapping[scene_name] = scene_cfg
    return mapping


def parse_tile_name(stem: str) -> tuple[str, int, int]:
    match = TILE_RE.match(stem)
    if not match:
        raise ValueError(f"Unexpected tile name format: {stem}")
    return match.group("scene"), int(match.group("row")), int(match.group("col"))


@st.cache_data(show_spinner=False)
def load_tile_records(config_path: str, split: str, prediction_dir: str | None, configs_dir: str | None) -> list[TileRecord]:
    cfg = load_config(config_path)
    scene_configs = discover_scene_configs(config_path, configs_dir)
    output_dir = resolve_path(cfg, cfg["project"]["output_dir"])
    if output_dir is None:
        raise ValueError("Config is missing project.output_dir")

    image_dir = output_dir / "tiles" / "images" / split
    label_dir = output_dir / "tiles" / "labels" / split

    pred_dir = Path(prediction_dir) if prediction_dir else output_dir / "runs" / "predict_test" / "labels"
    pred_dir = pred_dir if pred_dir.exists() else None

    records: list[TileRecord] = []
    for image_path in sorted(image_dir.glob("*.png")):
        stem = image_path.stem
        scene_name, row, col = parse_tile_name(stem)
        if scene_name not in scene_configs:
            continue
        gt_path = label_dir / f"{stem}.txt"
        pred_path = pred_dir / f"{stem}.txt" if pred_dir else None
        if pred_path and not pred_path.exists():
            pred_path = None
        records.append(
            TileRecord(
                stem=stem,
                scene_name=scene_name,
                row=row,
                col=col,
                image_path=image_path,
                gt_path=gt_path,
                pred_path=pred_path,
            )
        )
    return records


def read_yolo_boxes(path: Path | None) -> list[dict[str, float]]:
    if path is None or not path.exists():
        return []
    boxes: list[dict[str, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:5])
        conf = float(parts[5]) if len(parts) > 5 else None
        boxes.append({"class_id": class_id, "xc": xc, "yc": yc, "w": w, "h": h, "conf": conf})
    return boxes


def yolo_box_to_pixels(box: dict[str, float], width: int, height: int) -> tuple[int, int, int, int]:
    x_center = box["xc"] * width
    y_center = box["yc"] * height
    box_w = box["w"] * width
    box_h = box["h"] * height
    x1 = int(round(x_center - box_w / 2))
    y1 = int(round(y_center - box_h / 2))
    x2 = int(round(x_center + box_w / 2))
    y2 = int(round(y_center + box_h / 2))
    return x1, y1, x2, y2


def draw_boxes(image: np.ndarray, gt_boxes: list[dict[str, float]], pred_boxes: list[dict[str, float]]) -> np.ndarray:
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for box in gt_boxes:
        x1, y1, x2, y2 = yolo_box_to_pixels(box, width, height)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, "GT", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    for box in pred_boxes:
        x1, y1, x2, y2 = yolo_box_to_pixels(box, width, height)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 80, 80), 2)
        label = f"Pred {box['conf']:.2f}" if box.get("conf") is not None else "Pred"
        cv2.putText(annotated, label, (x1, min(height - 6, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 80), 1)
    return annotated


def stretch_band(band: np.ndarray) -> np.ndarray:
    valid = band[np.isfinite(band) & (band > 0)]
    if valid.size == 0:
        return np.zeros_like(band, dtype=np.uint8)
    lo, hi = np.percentile(valid, [2, 98])
    if hi <= lo:
        hi = lo + 1e-6
    stretched = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    return (stretched * 255).astype(np.uint8)


def render_rgb_cube(cube: dict[str, np.ndarray], mode: str, single_band: str) -> np.ndarray:
    if mode == "Natural RGB":
        channels = [cube["red"], cube["green"], cube["blue"]]
    elif mode == "Color Infrared":
        channels = [cube["nir"], cube["red"], cube["green"]]
    elif mode == "SWIR Geology":
        channels = [cube["swir1"], cube["nir"], cube["red"]]
    elif mode == "SWIR2-SWIR1-Red":
        channels = [cube["swir2"], cube["swir1"], cube["red"]]
    else:
        band = stretch_band(cube[single_band])
        return np.dstack([band, band, band])
    return np.dstack([stretch_band(channel) for channel in channels])


@st.cache_data(show_spinner=False)
def load_source_tile(config_path: str, scene_name: str, row: int, col: int, configs_dir: str | None) -> tuple[dict[str, np.ndarray], int]:
    scene_configs = discover_scene_configs(config_path, configs_dir)
    scene_cfg = scene_configs[scene_name]
    raster_path = resolve_path(scene_cfg, scene_cfg["data"]["raster_path"])
    tile_size = int(scene_cfg["preprocessing"]["tile_size"])
    band_map = scene_cfg["data"]["raster_band_map"]
    assert raster_path is not None

    with rasterio.open(raster_path) as src:
        window = Window(col, row, tile_size, tile_size)
        cube_raw = src.read(window=window, boundless=True, fill_value=0)

    cube = {
        name: cube_raw[index - 1].astype(np.float32)
        for name, index in band_map.items()
    }
    return cube, tile_size


def build_tile_options(records: list[TileRecord], only_gt: bool, only_pred: bool) -> list[TileRecord]:
    filtered = []
    for record in records:
        gt_boxes = read_yolo_boxes(record.gt_path)
        pred_boxes = read_yolo_boxes(record.pred_path)
        if only_gt and not gt_boxes:
            continue
        if only_pred and not pred_boxes:
            continue
        filtered.append(record)
    return filtered


def find_default_prediction_dir(cfg: dict[str, Any]) -> Path | None:
    output_dir = resolve_path(cfg, cfg["project"]["output_dir"])
    assert output_dir is not None
    candidates = [
        output_dir / "runs" / "predict_test" / "labels",
        output_dir / "runs" / "predict" / "labels",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="Mineral YOLO Review Viewer", layout="wide")
    st.title("Mineral YOLO Review Viewer")

    cfg = load_config(args.config)
    default_pred_dir = find_default_prediction_dir(cfg)
    prediction_dir = args.prediction_dir or (str(default_pred_dir) if default_pred_dir else None)

    records = load_tile_records(args.config, args.split, prediction_dir, args.configs_dir)
    if not records:
        st.error("No tiles were found for the selected split.")
        return

    st.sidebar.header("Dataset")
    st.sidebar.write(f"Config: `{args.config}`")
    st.sidebar.write(f"Split: `{args.split}`")
    if prediction_dir:
        st.sidebar.write(f"Predictions: `{prediction_dir}`")

    only_gt = st.sidebar.checkbox("Only tiles with true labels", value=True)
    only_pred = st.sidebar.checkbox("Only tiles with predictions", value=False)
    filtered_records = build_tile_options(records, only_gt, only_pred)
    if not filtered_records:
        st.warning("No tiles match the current filters.")
        return

    tile_labels = [
        f"{record.stem} | GT {len(read_yolo_boxes(record.gt_path))} | Pred {len(read_yolo_boxes(record.pred_path))}"
        for record in filtered_records
    ]
    selected_label = st.sidebar.selectbox("Tile", tile_labels, index=0)
    selected_record = filtered_records[tile_labels.index(selected_label)]

    original_mode = st.sidebar.selectbox(
        "Original render",
        ["Natural RGB", "Color Infrared", "SWIR Geology", "SWIR2-SWIR1-Red", "Single Band"],
    )
    single_band = st.sidebar.selectbox(
        "Single band",
        ["blue", "green", "red", "nir", "rededge1", "nir_narrow", "swir1", "swir2"],
        index=2,
    )
    show_boxes = st.sidebar.checkbox("Show boxes", value=True)

    gt_boxes = read_yolo_boxes(selected_record.gt_path)
    pred_boxes = read_yolo_boxes(selected_record.pred_path)
    source_cube, tile_size = load_source_tile(
        args.config,
        selected_record.scene_name,
        selected_record.row,
        selected_record.col,
        args.configs_dir,
    )

    original_image = render_rgb_cube(source_cube, original_mode, single_band)
    feature_image = cv2.cvtColor(cv2.imread(str(selected_record.image_path)), cv2.COLOR_BGR2RGB)
    predicted_image = feature_image.copy()
    if selected_record.pred_path and selected_record.pred_path.exists():
        predict_dir = Path(prediction_dir).parent if prediction_dir else None
        candidate = predict_dir / f"{selected_record.stem}.jpg" if predict_dir else None
        if candidate and candidate.exists():
            predicted_image = cv2.cvtColor(cv2.imread(str(candidate)), cv2.COLOR_BGR2RGB)

    if show_boxes:
        original_image = draw_boxes(original_image, gt_boxes, pred_boxes)
        feature_image = draw_boxes(feature_image, gt_boxes, pred_boxes)
        predicted_image = draw_boxes(predicted_image, gt_boxes, pred_boxes)

    left, middle, right = st.columns(3)
    left.subheader("Original Earth Image")
    left.image(original_image, use_container_width=True)
    middle.subheader("Model Input")
    middle.image(feature_image, use_container_width=True)
    right.subheader("Model Output")
    right.image(predicted_image, use_container_width=True)

    st.subheader("Tile Details")
    meta_col1, meta_col2, meta_col3 = st.columns(3)
    meta_col1.metric("True boxes", len(gt_boxes))
    meta_col2.metric("Predicted boxes", len(pred_boxes))
    meta_col3.metric("Tile size", tile_size)
    st.write(
        {
            "tile": selected_record.stem,
            "scene": selected_record.scene_name,
            "row": selected_record.row,
            "col": selected_record.col,
            "source_image": str(selected_record.image_path),
            "gt_labels": str(selected_record.gt_path),
            "pred_labels": str(selected_record.pred_path) if selected_record.pred_path else None,
        }
    )

    if gt_boxes:
        st.subheader("True labels")
        st.json(gt_boxes)
    if pred_boxes:
        st.subheader("Predicted labels")
        st.json(pred_boxes)


if __name__ == "__main__":
    main()
