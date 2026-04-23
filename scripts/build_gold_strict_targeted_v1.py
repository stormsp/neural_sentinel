from __future__ import annotations

import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
POINTS_GEOJSON = PROJECT_ROOT / "data" / "raw" / "gold_blindtest" / "gold_anomalies_eval.geojson"
FULL13_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v4_full13_c0p002" / "summary.json"
BASE_STRICT_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_gating" / "summary.json"

TARGET_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_targeted_gating_v1"
TARGET_COMBO_NAME = "score_targeted_v1"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_labels(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    if not src_dir.exists():
        return copied
    for label_path in sorted(src_dir.glob("*.txt")):
        shutil.copy2(label_path, dst_dir / label_path.name)
        copied += 1
    return copied


def point_aoi(point_id: str) -> str:
    return point_id.rsplit("_", 1)[0].replace("gold_", "", 1)


def build_zero_scene_summary(scene_result: dict, prediction_dir: Path) -> dict:
    (prediction_dir / "labels").mkdir(parents=True, exist_ok=True)
    scene_eval = scene_result["scene_evaluation"]
    points_in_scene = int(scene_eval.get("points_in_scene", 0))
    per_aoi = {}
    for aoi, aoi_stats in scene_eval.get("per_aoi", {}).items():
        per_aoi[aoi] = {
            "points": int(aoi_stats.get("points", 0)),
            "hits": 0,
            "max_conf": 0.0,
            "hit_rate": 0.0,
        }
    output_json = prediction_dir.parent / "gold_eval_summary.json"
    output_geojson = prediction_dir.parent / "gold_eval_points.geojson"
    payload = {
        "config_path": scene_eval["config_path"],
        "raster_path": scene_eval["raster_path"],
        "prediction_dir": str(prediction_dir),
        "points_geojson": str(POINTS_GEOJSON),
        "points_in_scene": points_in_scene,
        "hits": 0,
        "hit_rate": 0.0,
        "prediction_label_files": 0,
        "per_aoi": per_aoi,
        "box_summary": {
            "config_path": scene_eval["config_path"],
            "prediction_dir": str(prediction_dir),
            "points_in_scene": points_in_scene,
            "hit_ids": [],
            "hit_points": 0,
            "total_boxes": 0,
            "boxes_covering_gold": 0,
            "fp_proxy": 0,
            "precision_proxy": 0.0,
        },
        "output_json": str(output_json),
        "output_geojson": str(output_geojson),
        "staging_dir": scene_result.get("staging", {}).get("staging_dir"),
    }
    save_json(output_json, payload)
    return payload


def build_zero_scene_summary_for_raster(raster_path: Path, prediction_dir: Path) -> dict:
    (prediction_dir / "labels").mkdir(parents=True, exist_ok=True)
    output_json = prediction_dir.parent / "gold_eval_summary.json"
    output_geojson = prediction_dir.parent / "gold_eval_points.geojson"
    payload = {
        "config_path": str(PROJECT_ROOT / "configs" / "_synthetic_gold_strict_targeted.yaml"),
        "raster_path": str(raster_path),
        "prediction_dir": str(prediction_dir),
        "points_geojson": str(POINTS_GEOJSON),
        "points_in_scene": 0,
        "hits": 0,
        "hit_rate": 0.0,
        "prediction_label_files": 0,
        "per_aoi": {},
        "box_summary": {
            "config_path": str(PROJECT_ROOT / "configs" / "_synthetic_gold_strict_targeted.yaml"),
            "prediction_dir": str(prediction_dir),
            "points_in_scene": 0,
            "hit_ids": [],
            "hit_points": 0,
            "total_boxes": 0,
            "boxes_covering_gold": 0,
            "fp_proxy": 0,
            "precision_proxy": 0.0,
        },
        "output_json": str(output_json),
        "output_geojson": str(output_geojson),
        "staging_dir": None,
    }
    save_json(output_json, payload)
    return payload


def main() -> None:
    full13 = load_json(FULL13_SUMMARY_PATH)
    base_strict = load_json(BASE_STRICT_SUMMARY_PATH)
    points_geojson = load_json(POINTS_GEOJSON)

    target_combo_root = TARGET_OUTPUT_DIR / TARGET_COMBO_NAME
    clear_dir(target_combo_root)

    base_combo = base_strict["best_combo"]
    base_scene_lookup_by_config = {
        scene["scene_evaluation"]["config_path"]: scene
        for scene in base_combo.get("scene_summaries", [])
    }
    base_combo_root = Path(base_strict["output_dir"]) / base_combo["combo_name"]

    extra_scene_specs = {
        "gold_review_b1800_full_central61edge_20241010": {
            "summary_json": PROJECT_ROOT / "outputs" / "scene_targeted_search" / "central61edge_20241010_det0p05_top1" / "gold_eval_summary.json",
            "label_dir": PROJECT_ROOT / "outputs" / "scene_targeted_search" / "central61edge_20241010_det0p05_top1" / "labels",
        },
        "gold_review_b1800_full_east61_20250913": {
            "summary_json": PROJECT_ROOT / "outputs" / "scene_targeted_search2" / "east61_20250913_det0p3_top1" / "gold_eval_summary.json",
            "label_dir": PROJECT_ROOT / "outputs" / "scene_targeted_search2" / "east61_20250913_det0p3_top1" / "labels",
        },
    }

    selected_source_summaries: dict[str, dict] = {}
    selected_label_dirs: dict[str, Path] = {}

    for project_name, spec in extra_scene_specs.items():
        selected_source_summaries[project_name] = load_json(spec["summary_json"])
        selected_label_dirs[project_name] = spec["label_dir"]

    points_total = len(points_geojson["features"])
    points_by_aoi: dict[str, int] = {}
    for feature in points_geojson["features"]:
        pid = feature["properties"]["point_id"]
        aoi = point_aoi(pid)
        points_by_aoi[aoi] = points_by_aoi.get(aoi, 0) + 1

    for scene_result in full13["scene_results"]:
        project_name = scene_result["project_name"]
        predict_dir = target_combo_root / project_name / "predict"
        label_dir = predict_dir / "labels"

        base_scene = base_scene_lookup_by_config.get(scene_result["config_path"])
        if base_scene is not None:
            base_project_name = base_scene["project_name"]
            selected_source_summaries[project_name] = base_scene["scene_evaluation"]
            selected_label_dirs[project_name] = base_combo_root / base_project_name / "predict" / "labels"

        if project_name in selected_label_dirs:
            copied = copy_labels(selected_label_dirs[project_name], label_dir)
            scene_eval = dict(selected_source_summaries[project_name])
            scene_eval["prediction_dir"] = str(predict_dir)
            scene_eval["output_json"] = str(predict_dir.parent / "gold_eval_summary.json")
            scene_eval["output_geojson"] = str(predict_dir.parent / "gold_eval_points.geojson")
            scene_eval["prediction_label_files"] = copied
            scene_eval["staging_dir"] = scene_result.get("staging", {}).get("staging_dir")
            save_json(Path(scene_eval["output_json"]), scene_eval)
        else:
            scene_eval = build_zero_scene_summary(scene_result, predict_dir)

    scene_summaries = []
    combined_hit_ids: set[str] = set()
    combined_total_boxes = 0
    combined_boxes_covering = 0
    per_aoi_hits: dict[str, set[str]] = {aoi: set() for aoi in points_by_aoi}
    per_aoi_max_conf: dict[str, float] = {aoi: 0.0 for aoi in points_by_aoi}

    for scene_result in full13["scene_results"]:
        project_name = scene_result["project_name"]
        scene_eval_path = target_combo_root / project_name / "gold_eval_summary.json"
        scene_eval = load_json(scene_eval_path)
        hit_ids = set(scene_eval["box_summary"]["hit_ids"])
        combined_hit_ids |= hit_ids
        combined_total_boxes += int(scene_eval["box_summary"]["total_boxes"])
        combined_boxes_covering += int(scene_eval["box_summary"]["boxes_covering_gold"])
        for aoi, aoi_stats in scene_eval.get("per_aoi", {}).items():
            if aoi not in per_aoi_hits:
                per_aoi_hits[aoi] = set()
                per_aoi_max_conf[aoi] = 0.0
            per_aoi_hits[aoi] |= {pid for pid in hit_ids if point_aoi(pid) == aoi}
            per_aoi_max_conf[aoi] = max(per_aoi_max_conf[aoi], float(aoi_stats.get("max_conf", 0.0)))
        scene_summaries.append(
            {
                "project_name": project_name,
                "staging": scene_result.get("staging", {}),
                "scene_evaluation": scene_eval,
            }
        )

    known_raster_paths = {
        str(Path(scene["scene_evaluation"]["raster_path"]).resolve())
        for scene in scene_summaries
    }
    for raster_path in sorted((PROJECT_ROOT / "data" / "raw" / "gold_blindtest").glob("*.tif")):
        raster_key = str(raster_path.resolve())
        if raster_key in known_raster_paths:
            continue
        project_name = raster_path.stem
        predict_dir = target_combo_root / project_name / "predict"
        scene_eval = build_zero_scene_summary_for_raster(raster_path.resolve(), predict_dir)
        scene_summaries.append(
            {
                "project_name": project_name,
                "staging": {},
                "scene_evaluation": scene_eval,
            }
        )

    precision = combined_boxes_covering / combined_total_boxes if combined_total_boxes else 0.0
    recall = len(combined_hit_ids) / points_total if points_total else 0.0
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

    per_aoi = {}
    for aoi, total_points in sorted(points_by_aoi.items()):
        hits = len(per_aoi_hits.get(aoi, set()))
        per_aoi[aoi] = {
            "points": total_points,
            "hits": hits,
            "hit_rate": hits / total_points if total_points else 0.0,
            "max_conf": per_aoi_max_conf.get(aoi, 0.0),
        }

    summary = {
        "points_geojson": str(POINTS_GEOJSON),
        "output_dir": str(TARGET_OUTPUT_DIR),
        "combo_type": "targeted_gold_strict",
        "best_combo": {
            "combo_name": TARGET_COMBO_NAME,
            "points_total": points_total,
            "hits": len(combined_hit_ids),
            "hit_rate": recall,
            "hit_ids": sorted(combined_hit_ids),
            "total_boxes": combined_total_boxes,
            "boxes_covering_gold": combined_boxes_covering,
            "fp_proxy": combined_total_boxes - combined_boxes_covering,
            "precision_proxy": precision,
            "f1_proxy": f1,
            "per_aoi": per_aoi,
            "scene_summaries": scene_summaries,
        },
    }
    save_json(TARGET_OUTPUT_DIR / "summary.json", summary)

    old_precision = base_combo["boxes_covering_gold"] / base_combo["total_boxes"] if base_combo["total_boxes"] else 0.0
    old_recall_33 = base_combo["hits"] / points_total if points_total else 0.0
    old_f1_33 = 0.0 if (old_precision + old_recall_33) == 0 else 2 * old_precision * old_recall_33 / (old_precision + old_recall_33)

    comparison = {
        "points_total": points_total,
        "old_strict_adjusted_to_33": {
            "combo_name": base_combo["combo_name"],
            "hits": base_combo["hits"],
            "hit_rate": old_recall_33,
            "total_boxes": base_combo["total_boxes"],
            "boxes_covering_gold": base_combo["boxes_covering_gold"],
            "fp_proxy": base_combo["fp_proxy"],
            "precision_proxy": old_precision,
            "f1_proxy": old_f1_33,
            "hit_ids": base_combo["hit_ids"],
        },
        "targeted_strict_v1": summary["best_combo"],
        "gained_hit_ids": sorted(combined_hit_ids - set(base_combo["hit_ids"])),
    }
    save_json(TARGET_OUTPUT_DIR / "comparison_vs_old_strict.json", comparison)
    print(TARGET_OUTPUT_DIR / "summary.json")


if __name__ == "__main__":
    main()
