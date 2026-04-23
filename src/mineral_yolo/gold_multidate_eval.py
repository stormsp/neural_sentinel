from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .faster_rcnn import predict_faster_rcnn
from .gold_blindtest import evaluate_gold_anomalies_against_predictions
from .predict import run_prediction
from .retinanet import predict_retinanet


def _copy_all_tiles(config: dict[str, Any], staging_dir: Path) -> dict[str, Any]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None

    images_root = output_dir / "tiles" / "images"
    staging_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0
    for split_dir in sorted(images_root.glob("*")):
        if not split_dir.is_dir():
            continue
        for image_path in sorted(split_dir.glob("*")):
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                continue
            destination = staging_dir / image_path.name
            if destination.exists():
                skipped += 1
                continue
            try:
                os.link(image_path, destination)
            except OSError:
                shutil.copy2(image_path, destination)
            copied += 1

    return {
        "staging_dir": str(staging_dir),
        "images_copied": copied,
        "images_skipped_existing": skipped,
        "images_total": copied + skipped,
    }


def run_gold_multidate_evaluation(
    config_paths: list[str | Path],
    points_geojson: str | Path,
    weights: str | Path | None = None,
    conf: float = 0.05,
    imgsz: int | None = None,
    augment: bool = False,
    output_dir: str | Path | None = None,
    predictor: str = "yolo",
    backbone: str | None = None,
) -> dict[str, Any]:
    if not config_paths:
        raise ValueError("At least one config path is required.")

    first_config = load_config(config_paths[0])
    default_output_dir = resolve_path(first_config, "../outputs/gold_multidate_eval")
    assert default_output_dir is not None
    output_root = Path(output_dir) if output_dir else default_output_dir
    output_root.mkdir(parents=True, exist_ok=True)

    weights_path = Path(weights) if weights else None

    per_scene_results: list[dict[str, Any]] = []
    union_points: dict[str, dict[str, Any]] = {}
    per_aoi_union: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"points": set(), "hits": set(), "max_conf": 0.0}
    )

    for config_path in config_paths:
        config = load_config(config_path)
        project_name = str(config["project"]["name"])
        scene_dir = output_root / project_name
        staging_dir = scene_dir / "all_tiles"

        staging_info = _copy_all_tiles(config, staging_dir)
        if predictor == "yolo":
            predict_result = run_prediction(
                config,
                source=str(staging_dir),
                weights=str(weights_path) if weights_path else None,
                conf=conf,
                imgsz=imgsz,
                augment=augment,
                output_project_dir=str(scene_dir),
                output_name="predict",
                exist_ok=True,
            )
        elif predictor == "faster_rcnn":
            if weights_path is None:
                raise ValueError("weights are required for predictor='faster_rcnn'")
            prediction_dir = scene_dir / "predict"
            predict_result = predict_faster_rcnn(
                config=config,
                weights_path=weights_path,
                source_dir=staging_dir,
                output_dir=prediction_dir,
                score_threshold=conf,
                backbone=backbone,
            )
            predict_result["prediction_dir"] = str(prediction_dir)
            predict_result["imgsz"] = imgsz or int(config["training"].get("imgsz", 640))
            predict_result["augment"] = augment
            predict_result["conf"] = conf
        elif predictor == "retinanet":
            if weights_path is None:
                raise ValueError("weights are required for predictor='retinanet'")
            prediction_dir = scene_dir / "predict"
            predict_result = predict_retinanet(
                config=config,
                weights_path=weights_path,
                source_dir=staging_dir,
                output_dir=prediction_dir,
                score_threshold=conf,
                backbone=backbone,
            )
            predict_result["prediction_dir"] = str(prediction_dir)
            predict_result["imgsz"] = imgsz or int(config["training"].get("imgsz", 640))
            predict_result["augment"] = augment
            predict_result["conf"] = conf
        else:
            raise ValueError("predictor must be one of: yolo, faster_rcnn, retinanet")

        scene_summary_path = scene_dir / "gold_eval_summary.json"
        scene_geojson_path = scene_dir / "gold_eval_points.geojson"
        scene_eval = evaluate_gold_anomalies_against_predictions(
            config_path=config_path,
            points_geojson=points_geojson,
            prediction_dir=predict_result["prediction_dir"],
            output_json=scene_summary_path,
            output_geojson=scene_geojson_path,
        )

        scene_points = json.loads(scene_geojson_path.read_text(encoding="utf-8")).get("features", [])
        for feature in scene_points:
            properties = dict(feature.get("properties", {}))
            point_id = str(properties.get("point_id", ""))
            if not point_id:
                continue
            aoi_name = str(properties.get("aoi_name", "unknown"))
            hit = bool(properties.get("hit", False))
            best_conf = float(properties.get("best_conf", 0.0))

            entry = union_points.setdefault(
                point_id,
                {
                    "point_id": point_id,
                    "aoi_name": aoi_name,
                    "hit": False,
                    "best_conf": 0.0,
                    "hit_scenes": [],
                },
            )
            if hit:
                entry["hit"] = True
                entry["best_conf"] = max(float(entry["best_conf"]), best_conf)
                entry["hit_scenes"].append(project_name)

            per_aoi_union[aoi_name]["points"].add(point_id)
            if hit:
                per_aoi_union[aoi_name]["hits"].add(point_id)
                per_aoi_union[aoi_name]["max_conf"] = max(per_aoi_union[aoi_name]["max_conf"], best_conf)

        per_scene_results.append(
            {
                "config_path": str(Path(config_path)),
                "project_name": project_name,
                "staging": staging_info,
                "prediction": predict_result,
                "scene_evaluation": scene_eval,
                "scene_summary_path": str(scene_summary_path),
                "scene_geojson_path": str(scene_geojson_path),
            }
        )

    union_hits = sorted(point_id for point_id, info in union_points.items() if info["hit"])
    union_summary = {
        "points_total": len(union_points),
        "hits": len(union_hits),
        "hit_rate": (len(union_hits) / len(union_points)) if union_points else 0.0,
        "hit_ids": union_hits,
    }

    per_aoi_summary = {}
    for aoi_name, data in per_aoi_union.items():
        total_points = len(data["points"])
        hit_points = len(data["hits"])
        per_aoi_summary[aoi_name] = {
            "points": total_points,
            "hits": hit_points,
            "hit_rate": (hit_points / total_points) if total_points else 0.0,
            "max_conf": float(data["max_conf"]),
        }

    summary = {
        "config_paths": [str(Path(path)) for path in config_paths],
        "points_geojson": str(Path(points_geojson)),
        "weights": str(weights_path) if weights_path else None,
        "conf": float(conf),
        "imgsz": imgsz,
        "augment": augment,
        "predictor": predictor,
        "backbone": backbone,
        "output_dir": str(output_root),
        "scene_results": per_scene_results,
        "union": union_summary,
        "per_aoi_union": per_aoi_summary,
    }
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary
