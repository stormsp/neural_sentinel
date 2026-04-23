from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .gold_blindtest import evaluate_gold_anomalies_against_predictions
from .tile_classifier import (
    gate_detector_predictions_with_scores,
    predict_tile_classifier_source,
)


def _safe_name(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def _harmonic(a: float, b: float) -> float:
    return (2 * a * b) / (a + b) if (a + b) > 0 else 0.0


def optimize_gold_false_positives(
    multidate_summary_path: str | Path,
    classifier_config_path: str | Path,
    classifier_run_dir: str | Path,
    points_geojson: str | Path,
    output_dir: str | Path,
    detector_thresholds: list[float],
    classifier_thresholds: list[float],
    max_boxes_per_image_options: list[int] | None = None,
) -> dict[str, Any]:
    multidate_summary_path = Path(multidate_summary_path)
    summary = json.loads(multidate_summary_path.read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    max_boxes_per_image_options = max_boxes_per_image_options or [0]

    points_data = json.loads(Path(points_geojson).read_text(encoding="utf-8"))
    all_point_ids = {
        str(feature.get("properties", {}).get("point_id", ""))
        for feature in points_data.get("features", [])
        if str(feature.get("properties", {}).get("point_id", ""))
    }

    scene_infos: list[dict[str, Any]] = []
    classifier_scores_root = output_dir / "classifier_scores"
    classifier_scores_root.mkdir(parents=True, exist_ok=True)
    for scene in summary["scene_results"]:
        project_name = str(scene["project_name"])
        staging_dir = Path(scene["staging"]["staging_dir"])
        prediction_dir = Path(scene["prediction"]["prediction_dir"])
        config_path = Path(scene["config_path"])
        scores_path = classifier_scores_root / f"{project_name}.json"
        if scores_path.exists():
            classifier_scores = json.loads(scores_path.read_text(encoding="utf-8"))["probs"]
        else:
            classifier_pred = predict_tile_classifier_source(
                config_path=classifier_config_path,
                classifier_run_dir=classifier_run_dir,
                source_dir=staging_dir,
                output_json=scores_path,
            )
            classifier_scores = classifier_pred["probs"]
        scene_infos.append(
            {
                "project_name": project_name,
                "config_path": config_path,
                "prediction_dir": prediction_dir,
                "classifier_scores": classifier_scores,
            }
        )

    combos: list[dict[str, Any]] = []
    best_combo: dict[str, Any] | None = None
    for det_thr in detector_thresholds:
        for cls_thr in classifier_thresholds:
            for max_boxes in max_boxes_per_image_options:
                combo_name = f"det_{_safe_name(det_thr)}__cls_{_safe_name(cls_thr)}__top_{max_boxes if max_boxes else 'all'}"
                combo_root = output_dir / combo_name
                union_hit_ids: set[str] = set()
                covered_point_ids: set[str] = set()
                total_boxes = 0
                total_cover_boxes = 0
                per_aoi_union: dict[str, dict[str, Any]] = defaultdict(
                    lambda: {"points": set(), "hits": set(), "max_conf": 0.0}
                )
                scene_summaries: list[dict[str, Any]] = []

                for scene in scene_infos:
                    gated_dir = combo_root / scene["project_name"] / "predict"
                    gate_summary = gate_detector_predictions_with_scores(
                        detector_prediction_dir=scene["prediction_dir"],
                        image_scores=scene["classifier_scores"],
                        tile_threshold=cls_thr,
                        detection_conf_threshold=det_thr,
                        max_boxes_per_image=max_boxes if max_boxes > 0 else None,
                        output_dir=gated_dir,
                    )
                    scene_eval = evaluate_gold_anomalies_against_predictions(
                        config_path=scene["config_path"],
                        points_geojson=points_geojson,
                        prediction_dir=gated_dir,
                        output_json=combo_root / scene["project_name"] / "gold_eval_summary.json",
                        output_geojson=combo_root / scene["project_name"] / "gold_eval_points.geojson",
                    )
                    total_boxes += int(scene_eval["box_summary"]["total_boxes"])
                    total_cover_boxes += int(scene_eval["box_summary"]["boxes_covering_gold"])

                    scene_points = json.loads(
                        Path(scene_eval["output_geojson"]).read_text(encoding="utf-8")
                    ).get("features", [])
                    for feature in scene_points:
                        props = feature.get("properties", {})
                        point_id = str(props.get("point_id", ""))
                        if not point_id:
                            continue
                        covered_point_ids.add(point_id)
                        aoi_name = str(props.get("aoi_name", "unknown"))
                        hit = bool(props.get("hit", False))
                        best_conf = float(props.get("best_conf", 0.0))
                        per_aoi_union[aoi_name]["points"].add(point_id)
                        if hit:
                            union_hit_ids.add(point_id)
                            per_aoi_union[aoi_name]["hits"].add(point_id)
                            per_aoi_union[aoi_name]["max_conf"] = max(
                                per_aoi_union[aoi_name]["max_conf"], best_conf
                            )

                    scene_summaries.append(
                        {
                            "project_name": scene["project_name"],
                            "gate": gate_summary,
                            "scene_evaluation": scene_eval,
                        }
                    )

                covered_point_ids &= all_point_ids
                covered_points = len(covered_point_ids)
                hits = len(union_hit_ids)
                hit_rate = (hits / covered_points) if covered_points else 0.0
                precision_proxy = (total_cover_boxes / total_boxes) if total_boxes else 0.0
                fp_proxy = max(0, total_boxes - total_cover_boxes)
                fp_per_hit = (fp_proxy / hits) if hits else None
                f1_proxy = _harmonic(hit_rate, precision_proxy)

                per_aoi_summary = {
                    aoi_name: {
                        "points": len(data["points"]),
                        "hits": len(data["hits"]),
                        "hit_rate": (len(data["hits"]) / len(data["points"])) if data["points"] else 0.0,
                        "max_conf": float(data["max_conf"]),
                    }
                    for aoi_name, data in per_aoi_union.items()
                }
                combo_summary = {
                    "combo_name": combo_name,
                    "detector_threshold": det_thr,
                    "classifier_threshold": cls_thr,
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
                    "fp_per_hit": fp_per_hit,
                    "per_aoi": per_aoi_summary,
                    "scene_summaries": scene_summaries,
                }
                (combo_root / "summary.json").write_text(
                    json.dumps(combo_summary, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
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
        "multidate_summary_path": str(multidate_summary_path),
        "classifier_config_path": str(Path(classifier_config_path)),
        "classifier_run_dir": str(Path(classifier_run_dir)),
        "points_geojson": str(Path(points_geojson)),
        "output_dir": str(output_dir),
        "detector_thresholds": detector_thresholds,
        "classifier_thresholds": classifier_thresholds,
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
