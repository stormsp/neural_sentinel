from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window, bounds as window_bounds

from .config import load_config, resolve_path


DEFAULT_AOIS: dict[str, tuple[float, float, float, float]] = {
    "west63": (145.95, 62.85, 146.45, 63.10),
    "central61": (151.00, 61.45, 152.05, 62.05),
    "west61": (147.20, 60.85, 147.50, 61.08),
    "east61": (152.63, 60.80, 153.15, 61.06),
}


TILE_NAME_RE = re.compile(r"tile_r(?P<row>\d+)_c(?P<col>\d+)")


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _within_bbox(
    lon: float,
    lat: float,
    bbox: tuple[float, float, float, float],
) -> bool:
    min_lon, min_lat, max_lon, max_lat = bbox
    return min_lon <= lon <= max_lon and min_lat <= lat <= max_lat


def _cluster_key(lon: float, lat: float, grid_deg: float) -> tuple[int, int]:
    return (math.floor(lon / grid_deg), math.floor(lat / grid_deg))


def _point_feature(
    lon: float,
    lat: float,
    properties: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": properties,
    }


def extract_gold_anomaly_points(
    xlsx_path: str | Path,
    output_geojson: str | Path,
    au_threshold: float = 0.1,
    grid_deg: float = 0.15,
    aois: dict[str, tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    aois = aois or DEFAULT_AOIS
    df = pd.read_excel(xlsx_path)
    required = {"AU", "X_GRAD", "Y_GRAD"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Excel is missing required columns: {sorted(missing)}")

    filtered = df[df["AU"].fillna(0) >= float(au_threshold)].copy()
    features: list[dict[str, Any]] = []
    per_aoi_summary: dict[str, Any] = {}

    cluster_counter = 0
    for aoi_name, bbox in aois.items():
        subset = filtered[
            filtered.apply(
                lambda row: _within_bbox(float(row["X_GRAD"]), float(row["Y_GRAD"]), bbox),
                axis=1,
            )
        ].copy()
        if subset.empty:
            per_aoi_summary[aoi_name] = {
                "rows": 0,
                "clusters": 0,
                "au_max": None,
            }
            continue

        subset["cluster_key"] = subset.apply(
            lambda row: _cluster_key(float(row["X_GRAD"]), float(row["Y_GRAD"]), grid_deg),
            axis=1,
        )

        aoi_clusters = 0
        for cluster_key, group in subset.groupby("cluster_key"):
            cluster_counter += 1
            aoi_clusters += 1
            lon = float(group["X_GRAD"].mean())
            lat = float(group["Y_GRAD"].mean())
            features.append(
                _point_feature(
                    lon,
                    lat,
                    {
                        "point_id": f"gold_{aoi_name}_{cluster_counter:03d}",
                        "aoi_name": aoi_name,
                        "cluster_key": f"{cluster_key[0]}_{cluster_key[1]}",
                        "sample_count": int(len(group)),
                        "au_max": float(group["AU"].max()),
                        "au_mean": float(group["AU"].mean()),
                    },
                )
            )

        per_aoi_summary[aoi_name] = {
            "rows": int(len(subset)),
            "clusters": int(aoi_clusters),
            "au_max": float(subset["AU"].max()),
        }

    output_path = _ensure_parent(output_geojson)
    geojson = {
        "type": "FeatureCollection",
        "name": "gold_anomaly_eval",
        "crs": {
            "type": "name",
            "properties": {"name": "EPSG:4326"},
        },
        "features": features,
    }
    output_path.write_text(json.dumps(geojson, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "xlsx_path": str(Path(xlsx_path)),
        "output_geojson": str(output_path),
        "au_threshold": float(au_threshold),
        "grid_deg": float(grid_deg),
        "aois": {name: list(bbox) for name, bbox in aois.items()},
        "points_total": int(len(features)),
        "per_aoi": per_aoi_summary,
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def _read_prediction_labels(prediction_dir: Path) -> list[Path]:
    labels_dir = prediction_dir / "labels" if (prediction_dir / "labels").exists() else prediction_dir
    return sorted(labels_dir.glob("*.txt"))


def _parse_tile_offsets(stem: str) -> tuple[int, int] | None:
    match = TILE_NAME_RE.search(stem)
    if not match:
        return None
    return int(match.group("row")), int(match.group("col"))


def _load_geojson_features(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data.get("features", []))


def _point_in_bbox(x: float, y: float, bbox: tuple[float, float, float, float]) -> bool:
    minx, miny, maxx, maxy = bbox
    return minx <= x <= maxx and miny <= y <= maxy


def _prediction_bbox_geo(
    tile_bounds: tuple[float, float, float, float],
    xc: float,
    yc: float,
    w: float,
    h: float,
) -> tuple[float, float, float, float]:
    left, bottom, right, top = tile_bounds
    span_x = right - left
    span_y = top - bottom
    x1 = left + (xc - w / 2.0) * span_x
    x2 = left + (xc + w / 2.0) * span_x
    y_max = top - (yc - h / 2.0) * span_y
    y_min = top - (yc + h / 2.0) * span_y
    return (x1, y_min, x2, y_max)


def summarize_prediction_boxes_against_gold_points(
    config_path: str | Path,
    points_geojson: str | Path,
    prediction_dir: str | Path,
    confidence_threshold: float = 0.0,
) -> dict[str, Any]:
    config = load_config(config_path)
    raster_path = resolve_path(config, config["data"]["raster_path"])
    if raster_path is None:
        raise ValueError("data.raster_path is missing in config")

    prediction_dir = Path(prediction_dir)
    label_files = _read_prediction_labels(prediction_dir)
    tile_size = int(config["preprocessing"]["tile_size"])
    point_features = _load_geojson_features(points_geojson)

    with rasterio.open(raster_path) as ds:
        transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        raster_bbox = ds.bounds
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

        total_boxes = 0
        boxes_covering_gold = 0
        hit_ids: set[str] = set()
        for label_path in label_files:
            offsets = _parse_tile_offsets(label_path.stem)
            if offsets is None:
                continue
            row_off, col_off = offsets
            tile_bounds = window_bounds(Window(col_off, row_off, tile_size, tile_size), ds.transform)
            lines = label_path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                conf = float(parts[5]) if len(parts) >= 6 else 0.0
                if conf < confidence_threshold:
                    continue
                xc, yc, w, h = map(float, parts[1:5])
                bbox_geo = _prediction_bbox_geo(tile_bounds, xc, yc, w, h)
                total_boxes += 1
                matched_ids = [point_id for x, y, point_id in scene_points if _point_in_bbox(x, y, bbox_geo)]
                if matched_ids:
                    boxes_covering_gold += 1
                    hit_ids.update(matched_ids)

    fp_proxy = max(0, total_boxes - boxes_covering_gold)
    precision_proxy = (boxes_covering_gold / total_boxes) if total_boxes else 0.0
    return {
        "config_path": str(Path(config_path)),
        "prediction_dir": str(prediction_dir),
        "points_in_scene": len(scene_points),
        "hit_ids": sorted(hit_ids),
        "hit_points": len(hit_ids),
        "total_boxes": total_boxes,
        "boxes_covering_gold": boxes_covering_gold,
        "fp_proxy": fp_proxy,
        "precision_proxy": precision_proxy,
    }


def evaluate_gold_anomalies_against_predictions(
    config_path: str | Path,
    points_geojson: str | Path,
    prediction_dir: str | Path,
    output_json: str | Path | None = None,
    output_geojson: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    raster_path = resolve_path(config, config["data"]["raster_path"])
    if raster_path is None:
        raise ValueError("data.raster_path is missing in config")

    prediction_dir = Path(prediction_dir)
    label_files = _read_prediction_labels(prediction_dir)
    tile_size = int(config["preprocessing"]["tile_size"])

    point_features = _load_geojson_features(points_geojson)
    with rasterio.open(raster_path) as ds:
        transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        raster_bbox = ds.bounds

        candidate_points: list[dict[str, Any]] = []
        for feature in point_features:
            coords = feature.get("geometry", {}).get("coordinates", [])
            if len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])
            x, y = transformer.transform(lon, lat)
            if not _point_in_bbox(x, y, (raster_bbox.left, raster_bbox.bottom, raster_bbox.right, raster_bbox.top)):
                continue
            candidate_points.append(
                {
                    "feature": feature,
                    "lon": lon,
                    "lat": lat,
                    "x": float(x),
                    "y": float(y),
                    "hit": False,
                    "best_conf": 0.0,
                    "best_tile": None,
                }
            )

        for label_path in label_files:
            offsets = _parse_tile_offsets(label_path.stem)
            if offsets is None:
                continue
            row_off, col_off = offsets
            tile_bounds = window_bounds(Window(col_off, row_off, tile_size, tile_size), ds.transform)
            lines = label_path.read_text(encoding="utf-8").splitlines()
            if not lines:
                continue
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                xc, yc, w, h = map(float, parts[1:5])
                conf = float(parts[5]) if len(parts) >= 6 else 0.0
                bbox_geo = _prediction_bbox_geo(tile_bounds, xc, yc, w, h)
                for point in candidate_points:
                    if _point_in_bbox(point["x"], point["y"], bbox_geo):
                        point["hit"] = True
                        if conf >= point["best_conf"]:
                            point["best_conf"] = conf
                            point["best_tile"] = label_path.stem

    hits = sum(1 for point in candidate_points if point["hit"])
    total = len(candidate_points)
    per_aoi: dict[str, dict[str, Any]] = defaultdict(lambda: {"points": 0, "hits": 0, "max_conf": 0.0})
    for point in candidate_points:
        aoi_name = str(point["feature"].get("properties", {}).get("aoi_name", "unknown"))
        per_aoi[aoi_name]["points"] += 1
        if point["hit"]:
            per_aoi[aoi_name]["hits"] += 1
            per_aoi[aoi_name]["max_conf"] = max(per_aoi[aoi_name]["max_conf"], float(point["best_conf"]))

    per_aoi_summary = {
        name: {
            **data,
            "hit_rate": (data["hits"] / data["points"]) if data["points"] else 0.0,
        }
        for name, data in per_aoi.items()
    }

    box_summary = summarize_prediction_boxes_against_gold_points(
        config_path=config_path,
        points_geojson=points_geojson,
        prediction_dir=prediction_dir,
        confidence_threshold=0.0,
    )

    summary = {
        "config_path": str(Path(config_path)),
        "raster_path": str(raster_path),
        "prediction_dir": str(prediction_dir),
        "points_geojson": str(Path(points_geojson)),
        "points_in_scene": total,
        "hits": hits,
        "hit_rate": (hits / total) if total else 0.0,
        "prediction_label_files": len(label_files),
        "per_aoi": per_aoi_summary,
        "box_summary": box_summary,
    }

    if output_json is not None:
        output_json_path = _ensure_parent(output_json)
        output_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["output_json"] = str(output_json_path)

    if output_geojson is not None:
        output_geojson_path = _ensure_parent(output_geojson)
        result_geojson = {
            "type": "FeatureCollection",
            "name": "gold_blindtest_results",
            "crs": {
                "type": "name",
                "properties": {"name": "EPSG:4326"},
            },
            "features": [],
        }
        for point in candidate_points:
            props = dict(point["feature"].get("properties", {}))
            props.update(
                {
                    "hit": bool(point["hit"]),
                    "best_conf": float(point["best_conf"]),
                    "best_tile": point["best_tile"],
                }
            )
            result_geojson["features"].append(_point_feature(point["lon"], point["lat"], props))
        output_geojson_path.write_text(json.dumps(result_geojson, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["output_geojson"] = str(output_geojson_path)

    return summary
