from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import Window, bounds as window_bounds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KDTree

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

_DATE_RE = re.compile(r"_(?P<date>\d{8})$")
_AOI_FEATURES = ("central61", "central61edge", "east61", "west61", "west63")
_BASE_FEATURE_NAMES = [
    "box_score",
    "detector_confidence",
    "xc",
    "yc",
    "bw",
    "bh",
    "area_norm",
    "aspect_ratio",
    "tile_box_count",
    "tile_score_rank",
    "tile_detector_rank",
    "tile_geom_dup_count",
    "scene_date_norm",
    "scene_has_date",
    "scene_is_edge",
    "n800_count",
    "n800_scenes",
    "n800_same_aoi",
    "n800_score_max",
    "n800_detector_max",
    "n800_score_mean",
    "n1500_count",
    "n1500_scenes",
    "n1500_same_aoi",
    "n1500_score_max",
    "n1500_detector_max",
    "n1500_score_mean",
    "n3000_count",
    "n3000_scenes",
    "n3000_same_aoi",
    "n3000_score_max",
    "n3000_detector_max",
    "n3000_score_mean",
]
FEATURE_NAMES = _BASE_FEATURE_NAMES + [f"aoi_{name}" for name in _AOI_FEATURES]


def _extract_aoi_name(scene_name: str) -> str:
    if "_full_" not in scene_name:
        return scene_name
    suffix = scene_name.split("_full_", 1)[1]
    match = _DATE_RE.search(suffix)
    if match:
        return suffix[: match.start()]
    return suffix


def _extract_scene_date_norm(scene_name: str) -> tuple[float, float]:
    match = _DATE_RE.search(scene_name)
    if not match:
        return 0.0, 0.0
    raw = match.group("date")
    year = int(raw[:4])
    month = int(raw[4:6])
    day = int(raw[6:8])
    ordinal = year * 372 + month * 31 + day
    return float(ordinal) / 1_000_000.0, 1.0


def _dedupe_score_candidates(
    lines: list[str],
    scores: list[float],
) -> list[tuple[float, float, str, tuple[float, float, float, float]]]:
    dedup: dict[tuple[float, float, float, float], tuple[float, float, str, tuple[float, float, float, float]]] = {}
    for idx, line in enumerate(lines):
        parts = line.split()
        if len(parts) < 5:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        det_conf = float(parts[5]) if len(parts) >= 6 else 0.0
        score = float(scores[idx]) if idx < len(scores) else 0.0
        geom_key = (round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6))
        candidate = (score, det_conf, line, geom_key)
        previous = dedup.get(geom_key)
        if previous is None or (score, det_conf) > (previous[0], previous[1]):
            dedup[geom_key] = candidate
    return sorted(dedup.values(), key=lambda item: (item[0], item[1]), reverse=True)


def _collect_gold_meta_rows(
    multidate_summary_path: str | Path,
    score_summary_path: str | Path,
    points_geojson: str | Path | None = None,
) -> dict[str, Any]:
    multidate_summary = json.loads(Path(multidate_summary_path).read_text(encoding="utf-8"))
    score_summary = json.loads(Path(score_summary_path).read_text(encoding="utf-8"))

    point_features = _load_geojson_features(points_geojson) if points_geojson else []
    point_records: list[tuple[float, float, str, str]] = []
    for feature in point_features:
        coords = feature.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            continue
        lon = float(coords[0])
        lat = float(coords[1])
        props = feature.get("properties", {})
        point_records.append(
            (
                lon,
                lat,
                str(props.get("point_id", "")),
                str(props.get("aoi_name", "")),
            )
        )

    rows: list[dict[str, Any]] = []
    scene_summaries: list[dict[str, Any]] = []

    for scene in multidate_summary["scene_results"]:
        scene_name = scene["project_name"]
        config = load_config(scene["config_path"])
        raster_path = resolve_path(config, config["data"]["raster_path"])
        if raster_path is None:
            raise ValueError(f"data.raster_path is missing for scene {scene_name}")
        prediction_dir = Path(scene["prediction"]["prediction_dir"])
        score_map = score_summary["scores"].get(scene_name, {})
        tile_size = int(config["preprocessing"]["tile_size"])
        aoi_name = _extract_aoi_name(scene_name)
        scene_date_norm, scene_has_date = _extract_scene_date_norm(scene_name)
        scene_is_edge = 1.0 if "edge" in aoi_name else 0.0

        with rasterio.open(raster_path) as dataset:
            to_scene = Transformer.from_crs("EPSG:4326", dataset.crs, always_xy=True)
            to_lonlat = Transformer.from_crs(dataset.crs, "EPSG:4326", always_xy=True)
            scene_points: list[tuple[float, float, str, str]] = []
            for lon, lat, point_id, point_aoi in point_records:
                x, y = to_scene.transform(lon, lat)
                if _point_in_bbox(
                    x,
                    y,
                    (dataset.bounds.left, dataset.bounds.bottom, dataset.bounds.right, dataset.bounds.top),
                ):
                    scene_points.append((x, y, point_id, point_aoi))

            scene_rows = 0
            for label_path in _read_prediction_labels(prediction_dir):
                offsets = _parse_tile_offsets(label_path.stem)
                if offsets is None:
                    continue
                row_off, col_off = offsets
                tile_bounds = window_bounds(Window(col_off, row_off, tile_size, tile_size), dataset.transform)
                lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if not lines:
                    continue
                scores = score_map.get(label_path.stem, [])

                ranked_by_score = sorted(
                    range(len(lines)),
                    key=lambda idx: (
                        float(scores[idx]) if idx < len(scores) else 0.0,
                        float(lines[idx].split()[5]) if len(lines[idx].split()) >= 6 else 0.0,
                    ),
                    reverse=True,
                )
                ranked_by_det = sorted(
                    range(len(lines)),
                    key=lambda idx: float(lines[idx].split()[5]) if len(lines[idx].split()) >= 6 else 0.0,
                    reverse=True,
                )
                score_rank_lookup = {box_index: rank + 1 for rank, box_index in enumerate(ranked_by_score)}
                det_rank_lookup = {box_index: rank + 1 for rank, box_index in enumerate(ranked_by_det)}
                geom_counts: dict[tuple[float, float, float, float], int] = defaultdict(int)
                parsed_lines: list[tuple[tuple[float, float, float, float], float, float]] = []
                for box_index, line in enumerate(lines):
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    xc, yc, bw, bh = map(float, parts[1:5])
                    det_conf = float(parts[5]) if len(parts) >= 6 else 0.0
                    geom_key = (round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6))
                    geom_counts[geom_key] += 1
                    parsed_lines.append((geom_key, float(det_conf), float(scores[box_index]) if box_index < len(scores) else 0.0))

                for box_index, line in enumerate(lines):
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    xc, yc, bw, bh = map(float, parts[1:5])
                    detector_conf = float(parts[5]) if len(parts) >= 6 else 0.0
                    box_score = float(scores[box_index]) if box_index < len(scores) else 0.0
                    bbox_geo = _prediction_bbox_geo(tile_bounds, xc, yc, bw, bh)
                    left, bottom, right, top = bbox_geo
                    center_x = (left + right) / 2.0
                    center_y = (bottom + top) / 2.0
                    center_lon, center_lat = to_lonlat.transform(center_x, center_y)
                    matched_ids = [
                        point_id
                        for x, y, point_id, _ in scene_points
                        if _point_in_bbox(x, y, bbox_geo)
                    ]
                    geom_key = (round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6))
                    row = {
                        "scene_name": scene_name,
                        "tile_name": label_path.stem,
                        "box_index": int(box_index),
                        "raw_line": line,
                        "box_score": box_score,
                        "detector_confidence": detector_conf,
                        "xc": float(xc),
                        "yc": float(yc),
                        "bw": float(bw),
                        "bh": float(bh),
                        "area_norm": float(bw * bh),
                        "aspect_ratio": float(bw / (bh + 1e-9)),
                        "tile_box_count": int(len(lines)),
                        "tile_score_rank": int(score_rank_lookup.get(box_index, len(lines))),
                        "tile_detector_rank": int(det_rank_lookup.get(box_index, len(lines))),
                        "tile_geom_dup_count": int(geom_counts.get(geom_key, 1)),
                        "scene_date_norm": float(scene_date_norm),
                        "scene_has_date": float(scene_has_date),
                        "scene_is_edge": float(scene_is_edge),
                        "aoi_name": aoi_name,
                        "center_lon": float(center_lon),
                        "center_lat": float(center_lat),
                        "geom_key": list(geom_key),
                        "matched_ids": matched_ids,
                        "label": int(bool(matched_ids)),
                    }
                    rows.append(row)
                    scene_rows += 1

        scene_summaries.append(
            {
                "scene_name": scene_name,
                "prediction_dir": str(prediction_dir),
                "rows": scene_rows,
            }
        )

    if not rows:
        raise ValueError("No meta-classifier rows were collected.")

    lat_reference = float(np.mean([row["center_lat"] for row in rows]))
    coords = np.array(
        [
            [
                row["center_lon"] * 111_320.0 * math.cos(math.radians(lat_reference)),
                row["center_lat"] * 110_540.0,
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    tree = KDTree(coords)
    for radius_m, prefix in ((800.0, "n800"), (1500.0, "n1500"), (3000.0, "n3000")):
        neighbor_indices = tree.query_radius(coords, r=radius_m)
        for row_index, indices in enumerate(neighbor_indices):
            neighbors = [rows[idx] for idx in indices if idx != row_index]
            rows[row_index][f"{prefix}_count"] = int(len(neighbors))
            rows[row_index][f"{prefix}_scenes"] = int(len({neighbor["scene_name"] for neighbor in neighbors}))
            rows[row_index][f"{prefix}_same_aoi"] = int(
                len([neighbor for neighbor in neighbors if neighbor["aoi_name"] == rows[row_index]["aoi_name"]])
            )
            rows[row_index][f"{prefix}_score_max"] = float(
                max([neighbor["box_score"] for neighbor in neighbors], default=0.0)
            )
            rows[row_index][f"{prefix}_detector_max"] = float(
                max([neighbor["detector_confidence"] for neighbor in neighbors], default=0.0)
            )
            rows[row_index][f"{prefix}_score_mean"] = float(
                np.mean([neighbor["box_score"] for neighbor in neighbors]) if neighbors else 0.0
            )

    for row in rows:
        for aoi_name in _AOI_FEATURES:
            row[f"aoi_{aoi_name}"] = 1.0 if row["aoi_name"] == aoi_name else 0.0

    return {
        "rows": rows,
        "scene_summaries": scene_summaries,
        "feature_names": FEATURE_NAMES,
    }


def _rows_to_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=np.float32)


def _train_meta_model(rows: list[dict[str, Any]], random_seed: int = 42) -> HistGradientBoostingClassifier:
    X = _rows_to_matrix(rows)
    y = np.array([int(row["label"]) for row in rows], dtype=np.int32)
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        class_weight="balanced",
        random_state=int(random_seed),
    )
    model.fit(X, y)
    return model


def _group_cv_summary(rows: list[dict[str, Any]], random_seed: int = 42) -> dict[str, Any]:
    X = _rows_to_matrix(rows)
    y = np.array([int(row["label"]) for row in rows], dtype=np.int32)
    groups = np.array([str(row["scene_name"]) for row in rows])
    unique_groups = sorted(set(groups.tolist()))
    n_splits = min(5, len(unique_groups))
    if n_splits < 2:
        return {
            "n_splits": 1,
            "folds": [],
            "precision_mean": None,
            "recall_mean": None,
            "f1_mean": None,
        }

    cv = GroupKFold(n_splits=n_splits)
    folds: list[dict[str, Any]] = []
    for fold_index, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
        model = HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.05,
            max_iter=300,
            class_weight="balanced",
            random_state=int(random_seed),
        )
        model.fit(X[train_idx], y[train_idx])
        probabilities = model.predict_proba(X[test_idx])[:, 1]
        predictions = (probabilities >= 0.5).astype(np.int32)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y[test_idx],
            predictions,
            average="binary",
            zero_division=0,
        )
        folds.append(
            {
                "fold": fold_index,
                "test_scenes": sorted(set(groups[test_idx].tolist())),
                "test_size": int(len(test_idx)),
                "test_positive": int(y[test_idx].sum()),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )
    return {
        "n_splits": n_splits,
        "folds": folds,
        "precision_mean": float(np.mean([fold["precision"] for fold in folds])) if folds else None,
        "recall_mean": float(np.mean([fold["recall"] for fold in folds])) if folds else None,
        "f1_mean": float(np.mean([fold["f1"] for fold in folds])) if folds else None,
    }


def _apply_meta_probabilities(rows: list[dict[str, Any]], probabilities: np.ndarray) -> None:
    for row, probability in zip(rows, probabilities.tolist()):
        row["meta_probability"] = float(probability)


def _write_gated_labels(
    rows: list[dict[str, Any]],
    output_dir: Path,
    probability_threshold: float,
    tie_band_delta: float = 0.0,
    max_boxes_per_image: int | None = 1,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_summaries: list[dict[str, Any]] = []
    total_boxes = 0
    by_scene_tile: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if float(row.get("meta_probability", 0.0)) >= float(probability_threshold):
            by_scene_tile[(str(row["scene_name"]), str(row["tile_name"]))].append(row)

    for (scene_name, tile_name), tile_rows in by_scene_tile.items():
        dedup: dict[tuple[float, float, float, float], dict[str, Any]] = {}
        for row in tile_rows:
            geom_key = tuple(float(v) for v in row["geom_key"])
            previous = dedup.get(geom_key)
            if previous is None or (
                float(row["meta_probability"]),
                float(row["detector_confidence"]),
            ) > (
                float(previous["meta_probability"]),
                float(previous["detector_confidence"]),
            ):
                dedup[geom_key] = row
        candidates = sorted(
            dedup.values(),
            key=lambda item: (
                float(item["meta_probability"]),
                float(item["detector_confidence"]),
            ),
            reverse=True,
        )
        if not candidates:
            continue
        top_probability = float(candidates[0]["meta_probability"])
        kept = [
            candidate
            for candidate in candidates
            if float(candidate["meta_probability"]) >= (top_probability - float(tie_band_delta))
        ]
        if max_boxes_per_image:
            kept = kept[: int(max_boxes_per_image)]
        if not kept:
            continue
        label_dir = output_dir / scene_name / "predict" / "labels"
        label_dir.mkdir(parents=True, exist_ok=True)
        (label_dir / f"{tile_name}.txt").write_text(
            "\n".join(str(candidate["raw_line"]) for candidate in kept),
            encoding="utf-8",
        )
        total_boxes += len(kept)

    per_scene: dict[str, dict[str, int]] = defaultdict(lambda: {"boxes_kept": 0, "files_with_detections": 0})
    for label_path in output_dir.glob("*/*/labels/*.txt"):
        project_name = label_path.parents[2].name
        lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            continue
        per_scene[project_name]["files_with_detections"] += 1
        per_scene[project_name]["boxes_kept"] += len(lines)
    for project_name, metrics in sorted(per_scene.items()):
        scene_summaries.append({"project_name": project_name, **metrics})

    summary = {
        "output_dir": str(output_dir),
        "probability_threshold": float(probability_threshold),
        "tie_band_delta": float(tie_band_delta),
        "max_boxes_per_image": int(max_boxes_per_image) if max_boxes_per_image else None,
        "total_boxes": int(total_boxes),
        "scene_summaries": scene_summaries,
    }
    save_metrics_summary(output_dir / "summary.json", summary)
    return summary


def train_gold_meta_classifier(
    score_summary_path: str | Path,
    points_geojson: str | Path,
    run_dir: str | Path,
    random_seed: int = 42,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    score_summary = json.loads(Path(score_summary_path).read_text(encoding="utf-8"))
    multidate_summary_path = Path(score_summary["multidate_summary_path"])
    feature_payload = _collect_gold_meta_rows(
        multidate_summary_path=multidate_summary_path,
        score_summary_path=score_summary_path,
        points_geojson=points_geojson,
    )
    rows = feature_payload["rows"]
    model = _train_meta_model(rows, random_seed=random_seed)
    probabilities = model.predict_proba(_rows_to_matrix(rows))[:, 1]
    _apply_meta_probabilities(rows, probabilities)

    model_path = run_dir / "gold_meta_classifier.joblib"
    joblib.dump(model, model_path)
    (run_dir / "feature_names.json").write_text(json.dumps(FEATURE_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")

    positives = int(sum(int(row["label"]) for row in rows))
    negatives = int(len(rows) - positives)
    (run_dir / "dataset_summary.json").write_text(
        json.dumps(
            {
                "rows_total": int(len(rows)),
                "positive_rows": positives,
                "negative_rows": negatives,
                "scene_summaries": feature_payload["scene_summaries"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    meta_score_summary = score_gold_meta_classifier(
        score_summary_path=score_summary_path,
        classifier_run_dir=run_dir,
        output_json=run_dir / "meta_score_summary.json",
    )
    gating_summary = search_gold_meta_gating(
        meta_score_summary_path=meta_score_summary["output_json"],
        points_geojson=points_geojson,
        output_dir=run_dir / "gating_search",
        probability_thresholds=[0.9, 0.95, 0.98, 0.99, 0.995, 0.999],
        tie_band_values=[0.0, 0.001, 0.005, 0.01],
        max_boxes_values=[1, 2, 3],
    )

    training_summary = {
        "score_summary_path": str(Path(score_summary_path)),
        "multidate_summary_path": str(multidate_summary_path),
        "points_geojson": str(Path(points_geojson)),
        "run_dir": str(run_dir),
        "model_path": str(model_path),
        "feature_names_path": str(run_dir / "feature_names.json"),
        "rows_total": int(len(rows)),
        "positive_rows": positives,
        "negative_rows": negatives,
        "group_cv": _group_cv_summary(rows, random_seed=random_seed),
        "gating_search_summary_path": str(run_dir / "gating_search" / "summary.json"),
        "best_gating": gating_summary.get("best_combo"),
    }
    save_metrics_summary(run_dir / "summary.json", training_summary)
    return training_summary


def score_gold_meta_classifier(
    score_summary_path: str | Path,
    classifier_run_dir: str | Path,
    output_json: str | Path,
) -> dict[str, Any]:
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    classifier_run_dir = Path(classifier_run_dir)
    model = joblib.load(classifier_run_dir / "gold_meta_classifier.joblib")
    feature_payload = _collect_gold_meta_rows(
        multidate_summary_path=json.loads(Path(score_summary_path).read_text(encoding="utf-8"))["multidate_summary_path"],
        score_summary_path=score_summary_path,
        points_geojson=None,
    )
    rows = feature_payload["rows"]
    probabilities = model.predict_proba(_rows_to_matrix(rows))[:, 1]
    _apply_meta_probabilities(rows, probabilities)

    scores: dict[str, dict[str, list[float]]] = defaultdict(dict)
    scene_tile_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        scene_tile_map[(str(row["scene_name"]), str(row["tile_name"]))].append(row)
    for (scene_name, tile_name), tile_rows in scene_tile_map.items():
        tile_rows_sorted = sorted(tile_rows, key=lambda item: int(item["box_index"]))
        scores[scene_name][tile_name] = [float(item["meta_probability"]) for item in tile_rows_sorted]

    summary = {
        "multidate_summary_path": str(
            json.loads(Path(score_summary_path).read_text(encoding="utf-8"))["multidate_summary_path"]
        ),
        "base_score_summary_path": str(Path(score_summary_path)),
        "classifier_run_dir": str(classifier_run_dir),
        "model_path": str(classifier_run_dir / "gold_meta_classifier.joblib"),
        "feature_names": FEATURE_NAMES,
        "scene_summaries": feature_payload["scene_summaries"],
        "scores": scores,
    }
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["output_json"] = str(output_json)
    return summary


def apply_gold_meta_classifier_gating(
    meta_score_summary_path: str | Path,
    output_dir: str | Path,
    probability_threshold: float,
    tie_band_delta: float = 0.0,
    max_boxes_per_image: int | None = 1,
) -> dict[str, Any]:
    meta_score_summary = json.loads(Path(meta_score_summary_path).read_text(encoding="utf-8"))
    base_score_summary = json.loads(Path(meta_score_summary["base_score_summary_path"]).read_text(encoding="utf-8"))
    multidate_summary = json.loads(Path(meta_score_summary["multidate_summary_path"]).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_scene = {scene["project_name"]: scene for scene in multidate_summary["scene_results"]}
    rows: list[dict[str, Any]] = []
    for scene_name, tile_map in meta_score_summary["scores"].items():
        prediction_dir = Path(by_scene[scene_name]["prediction"]["prediction_dir"])
        for label_path in _read_prediction_labels(prediction_dir):
            tile_scores = tile_map.get(label_path.stem, [])
            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                det_conf = float(parts[5]) if len(parts) >= 6 else 0.0
                rows.append(
                    {
                        "scene_name": scene_name,
                        "tile_name": label_path.stem,
                        "box_index": int(idx),
                        "raw_line": line,
                        "meta_probability": float(tile_scores[idx]) if idx < len(tile_scores) else 0.0,
                        "detector_confidence": float(det_conf),
                        "geom_key": [round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)],
                    }
                )

    summary = _write_gated_labels(
        rows=rows,
        output_dir=output_dir,
        probability_threshold=float(probability_threshold),
        tie_band_delta=float(tie_band_delta),
        max_boxes_per_image=max_boxes_per_image,
    )
    summary["meta_score_summary_path"] = str(Path(meta_score_summary_path))
    save_metrics_summary(output_dir / "summary.json", summary)
    return summary


def search_gold_meta_gating(
    meta_score_summary_path: str | Path,
    points_geojson: str | Path,
    output_dir: str | Path,
    probability_thresholds: list[float],
    tie_band_values: list[float],
    max_boxes_values: list[int],
) -> dict[str, Any]:
    meta_score_summary = json.loads(Path(meta_score_summary_path).read_text(encoding="utf-8"))
    multidate_summary = json.loads(Path(meta_score_summary["multidate_summary_path"]).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    point_features = _load_geojson_features(points_geojson)
    point_to_aoi = {
        str(feature.get("properties", {}).get("point_id", "")): str(feature.get("properties", {}).get("aoi_name", "unknown"))
        for feature in point_features
    }
    per_aoi_point_totals: dict[str, int] = defaultdict(int)
    for aoi_name in point_to_aoi.values():
        per_aoi_point_totals[aoi_name] += 1

    combos: list[dict[str, Any]] = []
    best_combo: dict[str, Any] | None = None
    for threshold in probability_thresholds:
        for tie_band in tie_band_values:
            for max_boxes in max_boxes_values:
                combo_name = (
                    f"prob_{str(threshold).replace('.', 'p')}"
                    f"_tie_{str(tie_band).replace('.', 'p')}"
                    f"_top_{max_boxes}"
                )
                combo_root = output_dir / combo_name
                gating_summary = apply_gold_meta_classifier_gating(
                    meta_score_summary_path=meta_score_summary_path,
                    output_dir=combo_root,
                    probability_threshold=float(threshold),
                    tie_band_delta=float(tie_band),
                    max_boxes_per_image=int(max_boxes),
                )

                covered_point_ids: set[str] = set()
                per_aoi_hits: dict[str, set[str]] = defaultdict(set)
                per_aoi_max_conf: dict[str, float] = defaultdict(float)
                scene_summaries: list[dict[str, Any]] = []
                total_boxes = 0
                total_cover_boxes = 0
                total_fp = 0

                for scene in multidate_summary["scene_results"]:
                    scene_name = scene["project_name"]
                    prediction_dir = combo_root / scene_name / "predict"
                    scene_eval = evaluate_gold_anomalies_against_predictions(
                        config_path=scene["config_path"],
                        prediction_dir=prediction_dir,
                        points_geojson=points_geojson,
                        output_json=combo_root / scene_name / "gold_eval_summary.json",
                        output_geojson=combo_root / scene_name / "gold_eval_points.geojson",
                    )
                    box_summary = summarize_prediction_boxes_against_gold_points(
                        config_path=scene["config_path"],
                        prediction_dir=prediction_dir,
                        points_geojson=points_geojson,
                    )
                    covered_point_ids.update(box_summary["hit_ids"])
                    total_boxes += int(box_summary["total_boxes"])
                    total_cover_boxes += int(box_summary["boxes_covering_gold"])
                    total_fp += int(box_summary["fp_proxy"])
                    for aoi_name, aoi_metrics in scene_eval.get("per_aoi", {}).items():
                        per_aoi_max_conf[aoi_name] = max(
                            per_aoi_max_conf.get(aoi_name, 0.0),
                            float(aoi_metrics.get("max_conf", 0.0)),
                        )
                    for point_id in box_summary["hit_ids"]:
                        aoi_name = point_to_aoi.get(point_id, "unknown")
                        per_aoi_hits[aoi_name].add(point_id)
                    scene_summaries.append(
                        {
                            "project_name": scene_name,
                            "scene_evaluation": scene_eval,
                            "box_summary": box_summary,
                        }
                    )

                points_total = len(_load_geojson_features(points_geojson))
                hits = len(covered_point_ids)
                hit_rate = hits / max(1, points_total)
                precision_proxy = total_cover_boxes / max(1, total_boxes)
                recall_proxy = hit_rate
                f1_proxy = (
                    (2.0 * precision_proxy * recall_proxy) / (precision_proxy + recall_proxy)
                    if (precision_proxy + recall_proxy) > 0
                    else 0.0
                )
                combo_summary = {
                    "combo_name": combo_name,
                    "probability_threshold": float(threshold),
                    "tie_band_delta": float(tie_band),
                    "max_boxes_per_image": int(max_boxes),
                    "points_total": int(points_total),
                    "hits": int(hits),
                    "hit_rate": float(hit_rate),
                    "hit_ids": sorted(covered_point_ids),
                    "total_boxes": int(total_boxes),
                    "boxes_covering_gold": int(total_cover_boxes),
                    "fp_proxy": int(total_fp),
                    "precision_proxy": float(precision_proxy),
                    "f1_proxy": float(f1_proxy),
                    "per_aoi": {
                        aoi_name: {
                            "points": int(per_aoi_point_totals.get(aoi_name, 0)),
                            "hits": int(len(per_aoi_hits.get(aoi_name, set()))),
                            "hit_rate": float(len(per_aoi_hits.get(aoi_name, set())) / max(1, per_aoi_point_totals.get(aoi_name, 0))),
                            "max_conf": float(per_aoi_max_conf.get(aoi_name, 0.0)),
                        }
                        for aoi_name in sorted(set(per_aoi_point_totals) | set(per_aoi_hits) | set(per_aoi_max_conf))
                    },
                    "scene_summaries": scene_summaries,
                }
                (combo_root / "summary.json").write_text(json.dumps(combo_summary, ensure_ascii=False, indent=2), encoding="utf-8")
                combos.append(combo_summary)
                if best_combo is None or (
                    combo_summary["f1_proxy"],
                    combo_summary["precision_proxy"],
                    combo_summary["hits"],
                    -combo_summary["fp_proxy"],
                    -combo_summary["total_boxes"],
                ) > (
                    best_combo["f1_proxy"],
                    best_combo["precision_proxy"],
                    best_combo["hits"],
                    -best_combo["fp_proxy"],
                    -best_combo["total_boxes"],
                ):
                    best_combo = combo_summary

    assert best_combo is not None
    summary = {
        "meta_score_summary_path": str(Path(meta_score_summary_path)),
        "points_geojson": str(Path(points_geojson)),
        "output_dir": str(output_dir),
        "best_combo": best_combo,
        "combos": combos,
    }
    save_metrics_summary(output_dir / "summary.json", summary)
    return summary
