from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
from docx import Document
from docx.shared import Inches
from rasterio.windows import Window

from .config import load_config, resolve_path


TILE_RE = re.compile(r"^(?P<scene>.+)__tile_r(?P<row>\d+)_c(?P<col>\d+)$")


@dataclass
class ExampleRecord:
    stem: str
    scene_name: str
    row: int
    col: int
    image_path: Path
    pred_image_path: Path
    gt_label_path: Path
    pred_label_path: Path
    top_conf: float


def parse_tile_name(stem: str) -> tuple[str, int, int]:
    match = TILE_RE.match(stem)
    if not match:
        raise ValueError(f"Unexpected tile name format: {stem}")
    return match.group("scene"), int(match.group("row")), int(match.group("col"))


def discover_scene_configs(config_path: str | Path, configs_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    cfg = load_config(config_path)
    root_dir = Path(cfg["_config_dir"])
    target_dir = Path(configs_dir) if configs_dir else root_dir
    mapping: dict[str, dict[str, Any]] = {}
    for yaml_path in sorted(target_dir.glob("*.yaml")):
        try:
            scene_cfg = load_config(yaml_path)
        except Exception:
            continue
        scene_name = scene_cfg.get("project", {}).get("name")
        if isinstance(scene_name, str) and scene_name:
            mapping[scene_name] = scene_cfg
    return mapping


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
        cv2.putText(annotated, "GT", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    for box in pred_boxes:
        x1, y1, x2, y2 = yolo_box_to_pixels(box, width, height)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 80, 80), 2)
        label = f"Pred {box['conf']:.2f}" if box.get("conf") is not None else "Pred"
        cv2.putText(annotated, label, (x1, min(height - 6, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 80), 1)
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


def render_original(cube: dict[str, np.ndarray], mode: str = "Natural RGB") -> np.ndarray:
    if mode == "Natural RGB":
        channels = [cube["red"], cube["green"], cube["blue"]]
    elif mode == "Color Infrared":
        channels = [cube["nir"], cube["red"], cube["green"]]
    elif mode == "SWIR Geology":
        channels = [cube["swir1"], cube["nir"], cube["red"]]
    else:
        channels = [cube["red"], cube["green"], cube["blue"]]
    return np.dstack([stretch_band(ch) for ch in channels])


def load_source_cube(scene_cfg: dict[str, Any], row: int, col: int) -> dict[str, np.ndarray]:
    raster_path = resolve_path(scene_cfg, scene_cfg["data"]["raster_path"])
    tile_size = int(scene_cfg["preprocessing"]["tile_size"])
    band_map = scene_cfg["data"]["raster_band_map"]
    assert raster_path is not None
    with rasterio.open(raster_path) as src:
        cube_raw = src.read(window=Window(col, row, tile_size, tile_size), boundless=True, fill_value=0)
    return {name: cube_raw[index - 1].astype(np.float32) for name, index in band_map.items()}


def choose_examples(
    config: dict[str, Any],
    scene_configs: dict[str, dict[str, Any]],
    split: str,
    limit: int,
) -> list[ExampleRecord]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    image_dir = output_dir / "tiles" / "images" / split
    gt_dir = output_dir / "tiles" / "labels" / split
    pred_dir = output_dir / "runs" / f"predict_{split}" / "labels"
    pred_img_dir = output_dir / "runs" / f"predict_{split}"

    examples: list[ExampleRecord] = []
    for pred_label_path in sorted(pred_dir.glob("*.txt")):
        pred_boxes = read_yolo_boxes(pred_label_path)
        if not pred_boxes:
            continue
        stem = pred_label_path.stem
        scene_name, row, col = parse_tile_name(stem)
        if scene_name not in scene_configs:
            continue
        gt_label_path = gt_dir / f"{stem}.txt"
        if not gt_label_path.exists() or not read_yolo_boxes(gt_label_path):
            continue
        top_conf = max(box.get("conf") or 0.0 for box in pred_boxes)
        image_path = image_dir / f"{stem}.png"
        pred_image_path = pred_img_dir / f"{stem}.jpg"
        if not image_path.exists() or not pred_image_path.exists():
            continue
        examples.append(
            ExampleRecord(
                stem=stem,
                scene_name=scene_name,
                row=row,
                col=col,
                image_path=image_path,
                pred_image_path=pred_image_path,
                gt_label_path=gt_label_path,
                pred_label_path=pred_label_path,
                top_conf=top_conf,
            )
        )
    examples.sort(key=lambda record: record.top_conf, reverse=True)
    return examples[:limit]


def make_panel(title: str, image: np.ndarray, width: int = 640, title_height: int = 42) -> np.ndarray:
    if image.shape[1] != width:
        scale = width / image.shape[1]
        image = cv2.resize(image, (width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    title_band = np.full((title_height, image.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(title_band, title, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    return np.vstack([title_band, image])


def build_comparison_image(
    record: ExampleRecord,
    scene_cfg: dict[str, Any],
    output_path: Path,
) -> None:
    gt_boxes = read_yolo_boxes(record.gt_label_path)
    pred_boxes = read_yolo_boxes(record.pred_label_path)

    original = render_original(load_source_cube(scene_cfg, record.row, record.col), mode="Natural RGB")
    original = draw_boxes(original, gt_boxes, pred_boxes)

    model_input = cv2.cvtColor(cv2.imread(str(record.image_path)), cv2.COLOR_BGR2RGB)
    model_input = draw_boxes(model_input, gt_boxes, pred_boxes)

    prediction = cv2.cvtColor(cv2.imread(str(record.pred_image_path)), cv2.COLOR_BGR2RGB)

    left = make_panel("Original Earth Image", original)
    middle = make_panel("Model Input", model_input)
    right = make_panel("Model Prediction", prediction)

    max_h = max(left.shape[0], middle.shape[0], right.shape[0])
    panels = []
    for panel in (left, middle, right):
        if panel.shape[0] < max_h:
            pad = np.full((max_h - panel.shape[0], panel.shape[1], 3), 255, dtype=np.uint8)
            panel = np.vstack([panel, pad])
        panels.append(panel)
    canvas = np.hstack(panels)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def export_detection_examples(
    config_path: str | Path,
    split: str = "test",
    limit: int = 4,
    output_dir: str | Path | None = None,
    docx_path: str | Path | None = None,
    configs_dir: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    scene_configs = discover_scene_configs(config_path, configs_dir)
    out_dir = Path(output_dir) if output_dir else Path(config["_config_dir"]) / ".." / "presentation_assets" / "exported_examples"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = choose_examples(config, scene_configs, split, limit)

    exported = []
    for idx, record in enumerate(examples, start=1):
        comparison_path = out_dir / f"{idx:02d}_{record.stem}_comparison.png"
        build_comparison_image(record, scene_configs[record.scene_name], comparison_path)
        exported.append((record, comparison_path))

    if docx_path is None:
        docx_path = out_dir / "detection_examples.docx"
    docx_path = Path(docx_path)

    document = Document()
    document.add_heading("Examples of Successful Mineral Prospect Detection", level=1)
    document.add_paragraph(
        "The document contains tiles where the trained model produced a positive detection. "
        "Each page shows the original Earth image, the model input tile and the prediction result."
    )

    for idx, (record, comparison_path) in enumerate(exported, start=1):
        gt_boxes = read_yolo_boxes(record.gt_label_path)
        pred_boxes = read_yolo_boxes(record.pred_label_path)
        document.add_heading(f"Example {idx}: {record.stem}", level=2)
        document.add_paragraph(
            f"Scene: {record.scene_name}\n"
            f"Tile row/col: {record.row}/{record.col}\n"
            f"True boxes: {len(gt_boxes)}\n"
            f"Predicted boxes: {len(pred_boxes)}\n"
            f"Top confidence: {record.top_conf:.3f}"
        )
        document.add_picture(str(comparison_path), width=Inches(7.2))
        if idx != len(exported):
            document.add_page_break()

    document.save(docx_path)
    return {
        "examples": len(exported),
        "output_dir": str(out_dir),
        "docx_path": str(docx_path),
        "images": [str(path) for _, path in exported],
    }
