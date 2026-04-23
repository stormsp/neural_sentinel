from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from .config import load_config, resolve_path
from .export_examples import load_source_cube, read_yolo_boxes, render_original, yolo_box_to_pixels


TILE_ONLY_RE = re.compile(r"^tile_r(?P<row>\d+)_c(?P<col>\d+)$")


def parse_tile_only(stem: str) -> tuple[int, int]:
    match = TILE_ONLY_RE.match(stem)
    if not match:
        raise ValueError(f"Unexpected gold tile format: {stem}")
    return int(match.group("row")), int(match.group("col"))


def _load_gold_rows(xlsx_path: str | Path, au_threshold: float = 0.1) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path)
    columns = {str(c).upper(): c for c in df.columns}
    lon_col = columns.get("X_GRAD")
    lat_col = columns.get("Y_GRAD")
    au_col = columns.get("AU")
    if lon_col is None or lat_col is None or au_col is None:
        raise ValueError("Excel file must contain X_GRAD, Y_GRAD and AU columns.")
    df = df[[lon_col, lat_col, au_col]].copy()
    df.columns = ["lon", "lat", "au"]
    df = df.dropna()
    df = df[df["au"] >= au_threshold].reset_index(drop=True)
    return df


def _scene_result_lookup(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for scene_result in summary["scene_results"]:
        scene_geojson_path = Path(scene_result["scene_geojson_path"])
        with scene_geojson_path.open("r", encoding="utf-8") as fh:
            geojson = json.load(fh)
        for feature in geojson.get("features", []):
            props = feature.get("properties", {})
            point_id = props.get("point_id")
            if not point_id:
                continue
            lookup[str(point_id)] = {
                "scene_result": scene_result,
                "properties": props,
                "geometry": feature.get("geometry"),
            }
    return lookup


def _rows_within_tile(
    raster_path: Path,
    tile_row: int,
    tile_col: int,
    tile_size: int,
    gold_rows: pd.DataFrame,
) -> list[dict[str, float]]:
    with rasterio.open(raster_path) as src:
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        points: list[dict[str, float]] = []
        for rec in gold_rows.itertuples(index=False):
            x, y = transformer.transform(float(rec.lon), float(rec.lat))
            row, col = src.index(x, y)
            if tile_row <= row < tile_row + tile_size and tile_col <= col < tile_col + tile_size:
                points.append(
                    {
                        "x": float(col - tile_col),
                        "y": float(row - tile_row),
                        "lon": float(rec.lon),
                        "lat": float(rec.lat),
                        "au": float(rec.au),
                    }
                )
    return points


def _cluster_point_local(
    raster_path: Path,
    tile_row: int,
    tile_col: int,
    geometry: dict[str, Any],
) -> tuple[int, int]:
    lon, lat = geometry["coordinates"]
    with rasterio.open(raster_path) as src:
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x, y = transformer.transform(float(lon), float(lat))
        row, col = src.index(x, y)
    return int(col - tile_col), int(row - tile_row)


def _draw_gold_points(
    image: np.ndarray,
    raw_points: list[dict[str, float]],
    cluster_xy: tuple[int, int],
    point_label: str,
) -> np.ndarray:
    canvas = image.copy()
    for pt in raw_points:
        cv2.circle(canvas, (int(round(pt["x"])), int(round(pt["y"]))), 7, (255, 215, 0), -1)
        cv2.circle(canvas, (int(round(pt["x"])), int(round(pt["y"]))), 10, (40, 40, 40), 1)
    cx, cy = cluster_xy
    cv2.drawMarker(canvas, (cx, cy), (0, 255, 255), cv2.MARKER_STAR, 26, 2)
    cv2.putText(
        canvas,
        point_label,
        (max(8, cx + 12), max(18, cy - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 255),
        2,
    )
    return canvas


def _draw_predictions(image: np.ndarray, pred_boxes: list[dict[str, float]], cluster_xy: tuple[int, int]) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for box in pred_boxes:
        x1, y1, x2, y2 = yolo_box_to_pixels(box, width, height)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 80, 80), 2)
        label = f"{box['conf']:.2f}" if box.get("conf") is not None else "pred"
        cv2.putText(canvas, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 80, 80), 2)
    cx, cy = cluster_xy
    cv2.drawMarker(canvas, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    return canvas


def _make_panel(title: str, image: np.ndarray, width: int = 640, title_height: int = 44) -> np.ndarray:
    if image.shape[1] != width:
        scale = width / image.shape[1]
        image = cv2.resize(image, (width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    title_band = np.full((title_height, image.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(title_band, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    return np.vstack([title_band, image])


def export_gold_excel_examples(
    summary_json: str | Path,
    points_geojson: str | Path,
    xlsx_path: str | Path,
    point_ids: list[str],
    output_dir: str | Path,
    au_threshold: float = 0.1,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with Path(summary_json).open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    points = gpd.read_file(points_geojson)
    points = points.set_index("point_id", drop=False)
    gold_rows = _load_gold_rows(xlsx_path, au_threshold=au_threshold)
    scene_lookup = _scene_result_lookup(summary)

    exported: list[dict[str, Any]] = []
    for point_id in point_ids:
        if point_id not in scene_lookup or point_id not in points.index:
            continue
        scene_entry = scene_lookup[point_id]
        props = scene_entry["properties"]
        best_tile = props.get("best_tile")
        if not best_tile:
            continue

        scene_result = scene_entry["scene_result"]
        cfg = load_config(scene_result["config_path"])
        tile_size = int(cfg["preprocessing"]["tile_size"])
        tile_row, tile_col = parse_tile_only(best_tile)

        raster_path = resolve_path(cfg, cfg["data"]["raster_path"])
        assert raster_path is not None
        raw_points = _rows_within_tile(raster_path, tile_row, tile_col, tile_size, gold_rows)
        cluster_xy = _cluster_point_local(raster_path, tile_row, tile_col, scene_entry["geometry"])

        original = render_original(load_source_cube(cfg, tile_row, tile_col), mode="Natural RGB")
        gold_overlay = _draw_gold_points(
            original,
            raw_points,
            cluster_xy,
            f"{point_id} | AUmax={props.get('au_max', 0):.3f}",
        )

        model_input = original.copy()
        staging_dir = scene_result.get("staging", {}).get("staging_dir")
        if staging_dir:
            model_input_path = Path(staging_dir) / f"{best_tile}.png"
            if model_input_path.exists():
                model_input_bgr = cv2.imread(str(model_input_path))
                if model_input_bgr is not None:
                    model_input = cv2.cvtColor(model_input_bgr, cv2.COLOR_BGR2RGB)

        pred_label_path = Path(scene_result["prediction"]["prediction_dir"]) / "labels" / f"{best_tile}.txt"
        pred_boxes = read_yolo_boxes(pred_label_path)
        pred_overlay = _draw_predictions(model_input, pred_boxes, cluster_xy)

        combined = pred_overlay.copy()
        combined = _draw_gold_points(combined, raw_points, cluster_xy, point_id)

        left = _make_panel("Original Earth Image", original)
        second = _make_panel("Model Input (Pseudo-color)", model_input)
        middle = _make_panel("Gold from Excel", gold_overlay)
        right = _make_panel("Neural Detection + Gold", combined)

        max_h = max(left.shape[0], second.shape[0], middle.shape[0], right.shape[0])
        panels = []
        for panel in (left, second, middle, right):
            if panel.shape[0] < max_h:
                pad = np.full((max_h - panel.shape[0], panel.shape[1], 3), 255, dtype=np.uint8)
                panel = np.vstack([panel, pad])
            panels.append(panel)
        canvas = np.hstack(panels)

        top_band = np.full((78, canvas.shape[1], 3), 250, dtype=np.uint8)
        meta_text = (
            f"Point: {point_id} | AOI: {props.get('aoi_name')} | Samples in cluster: {props.get('sample_count')} | "
            f"AUmax: {props.get('au_max', 0):.3f} | Best conf: {props.get('best_conf', 0):.3f} | "
            f"Excel points in tile: {len(raw_points)}"
        )
        cv2.putText(top_band, meta_text, (18, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2)
        canvas = np.vstack([top_band, canvas])

        output_path = output_dir / f"{point_id}_gold_vs_model.png"
        cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

        exported.append(
            {
                "point_id": point_id,
                "output_path": str(output_path),
                "aoi_name": props.get("aoi_name"),
                "sample_count": int(props.get("sample_count", 0)),
                "au_max": float(props.get("au_max", 0.0)),
                "best_conf": float(props.get("best_conf", 0.0)),
                "excel_points_in_tile": len(raw_points),
                "best_tile": best_tile,
            }
        )

    summary_out = {
        "summary_json": str(Path(summary_json)),
        "points_geojson": str(Path(points_geojson)),
        "xlsx_path": str(Path(xlsx_path)),
        "output_dir": str(output_dir),
        "examples": exported,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_out
