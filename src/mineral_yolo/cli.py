from __future__ import annotations

import argparse
import json

from .config import load_config, resolve_path
from .crossval import generate_crossval_splits
from .crossval_train import run_crossval_training
from .ensemble import evaluate_ensemble_prediction, evaluate_prediction_directories, run_ensemble_prediction
from .evaluate import run_evaluation
from .export_examples import export_detection_examples
from .export_gold_strict_report import export_gold_strict_report
from .export_russian_report import export_russian_report
from .export_teacher_update_report import export_teacher_update_report
from .feature_benchmark import run_feature_benchmark
from .faster_rcnn import evaluate_faster_rcnn, train_faster_rcnn
from .gold_blindtest import (
    evaluate_gold_anomalies_against_predictions,
    extract_gold_anomaly_points,
)
from .gold_fp_optimize import optimize_gold_false_positives
from .gold_multidate_eval import run_gold_multidate_evaluation
from .labels import split_dataset, write_yolo_labels
from .merge import merge_processed_datasets
from .optimize_inference import optimize_inference_threshold
from .predict import run_prediction
from .preprocess import run_preprocess, tile_feature_stack
from .retinanet import evaluate_retinanet, train_retinanet
from .sentinel2 import export_safe_stack
from .stac import export_stac_item_stack, search_sentinel2_items, summarize_stac_item
from .tile_classifier import (
    gate_detector_predictions_with_classifier,
    predict_tile_classifier_source,
    train_tile_classifier,
)
from .train import run_training


def command_preprocess(args):
    config = load_config(args.config)
    result = run_preprocess(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_labels(args):
    config = load_config(args.config)
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    stack_path = output_dir / "feature_stack.tif"
    tiles = tile_feature_stack(config, stack_path)
    stats = write_yolo_labels(config, tiles)
    splits = split_dataset(config, tiles)
    print(json.dumps({"labels": stats, "splits": splits}, ensure_ascii=False, indent=2))


def command_train(args):
    config = load_config(args.config)
    result = run_training(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_predict(args):
    config = load_config(args.config)
    result = run_prediction(
        config,
        source=args.source,
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        augment=args.augment,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_evaluate(args):
    config = load_config(args.config)
    result = run_evaluation(
        config,
        split=args.split,
        weights=args.weights,
        save_predictions=not args.no_save_predictions,
        conf=args.conf,
        imgsz=args.imgsz,
        augment=args.augment,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_optimize_inference(args):
    config = load_config(args.config)
    result = optimize_inference_threshold(
        config,
        split=args.split,
        weights=args.weights,
        iou_match=args.iou_match,
        min_conf=args.min_conf,
        threshold_step=args.threshold_step,
        augment=args.augment,
        imgsz=args.imgsz,
        fixed_threshold=args.fixed_threshold,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_export_examples(args):
    result = export_detection_examples(
        config_path=args.config,
        split=args.split,
        limit=args.limit,
        output_dir=args.output_dir,
        docx_path=args.docx,
        configs_dir=args.configs_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_export_russian_report(args):
    result = export_russian_report(
        config_path=args.config,
        merge_summary_path=args.merge_summary,
        examples_dir=args.examples_dir,
        output_docx=args.output_docx,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_export_gold_strict_report(args):
    result = export_gold_strict_report(
        strict_summary_path=args.strict_summary,
        raw_multidate_summary_path=args.raw_summary,
        raw_points_geojson=args.points_geojson,
        xlsx_path=args.xlsx,
        output_dir=args.output_dir,
        example_point_ids=args.example_point_ids,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_export_teacher_update_report(args):
    result = export_teacher_update_report(
        config_path=args.config,
        merge_summary_path=args.merge_summary,
        base_metrics_path=args.base_metrics,
        crossval_summary_path=args.crossval_summary,
        feature_benchmark_summary_path=args.feature_benchmark_summary,
        ensemble_metrics_path=args.ensemble_metrics,
        examples_dir=args.examples_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_crossval_splits(args):
    config = load_config(args.config)
    result = generate_crossval_splits(config, n_splits=args.n_splits)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_ensemble_predict(args):
    config = load_config(args.config)
    result = run_ensemble_prediction(
        config,
        weights=args.weights,
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        augment=args.augment,
        ensemble_iou=args.ensemble_iou,
        min_votes=args.min_votes,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_ensemble_evaluate(args):
    config = load_config(args.config)
    result = evaluate_ensemble_prediction(
        config,
        split=args.split,
        weights=args.weights,
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        augment=args.augment,
        ensemble_iou=args.ensemble_iou,
        min_votes=args.min_votes,
        iou_match=args.iou_match,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_ensemble_evaluate_dirs(args):
    config = load_config(args.config)
    result = evaluate_prediction_directories(
        config,
        prediction_dirs=args.prediction_dirs,
        split=args.split,
        ensemble_iou=args.ensemble_iou,
        min_votes=args.min_votes,
        confidence_threshold=args.confidence_threshold,
        iou_match=args.iou_match,
        output_name=args.output_name,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_import_sentinel2(args):
    result = export_safe_stack(args.safe_dir, args.output)
    print(json.dumps({"stack_path": str(result)}, ensure_ascii=False, indent=2))


def command_merge_datasets(args):
    result = merge_processed_datasets(
        config_paths=args.configs,
        output_dir=args.output_dir,
        project_name=args.project_name,
        train_negative_ratio=args.train_negative_ratio,
        train_positive_repeat=args.train_positive_repeat,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_feature_benchmark(args):
    result = run_feature_benchmark(
        base_config_path=args.config,
        output_root=args.output_root,
        candidates_path=args.candidates,
        epochs=args.epochs,
        split=args.split,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_crossval_train(args):
    result = run_crossval_training(
        config_path=args.config,
        n_splits=args.n_splits,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_search_sentinel2_stac(args):
    items = search_sentinel2_items(
        bbox=args.bbox,
        date_start=args.date_start,
        date_end=args.date_end,
        limit=args.limit,
        collection=args.collection,
        cloud_max=args.cloud_max,
    )
    print(
        json.dumps(
            {"items": [summarize_stac_item(item) for item in items]},
            ensure_ascii=False,
            indent=2,
        )
    )


def command_import_sentinel2_stac(args):
    result = export_stac_item_stack(
        item_id=args.item_id,
        output_tif=args.output,
        collection=args.collection,
        clip_bbox_wgs84=args.clip_bbox,
    )
    print(json.dumps({"stack_path": str(result)}, ensure_ascii=False, indent=2))


def command_tile_classifier_train(args):
    result = train_tile_classifier(
        config_path=args.config,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        lr=args.lr,
        run_name=args.run_name,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_tile_classifier_gate(args):
    result = gate_detector_predictions_with_classifier(
        config_path=args.config,
        classifier_run_dir=args.classifier_run_dir,
        detector_prediction_dir=args.detector_prediction_dir,
        split=args.split,
        threshold=args.threshold,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_tile_classifier_predict_source(args):
    result = predict_tile_classifier_source(
        config_path=args.config,
        classifier_run_dir=args.classifier_run_dir,
        source_dir=args.source_dir,
        output_json=args.output_json,
        batch_size=args.batch,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_faster_rcnn_train(args):
    result = train_faster_rcnn(
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        run_name=args.run_name,
        backbone=args.backbone,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_faster_rcnn_evaluate(args):
    result = evaluate_faster_rcnn(
        config_path=args.config,
        weights_path=args.weights,
        split=args.split,
        score_threshold=args.threshold,
        run_name=args.run_name,
        backbone=args.backbone,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_gold_blind_extract(args):
    result = extract_gold_anomaly_points(
        xlsx_path=args.xlsx,
        output_geojson=args.output,
        au_threshold=args.au_threshold,
        grid_deg=args.grid_deg,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_gold_blind_evaluate(args):
    result = evaluate_gold_anomalies_against_predictions(
        config_path=args.config,
        points_geojson=args.points,
        prediction_dir=args.prediction_dir,
        output_json=args.output_json,
        output_geojson=args.output_geojson,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_gold_multidate_evaluate(args):
    result = run_gold_multidate_evaluation(
        config_paths=args.configs,
        points_geojson=args.points,
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        augment=args.augment,
        output_dir=args.output_dir,
        predictor=args.predictor,
        backbone=args.backbone,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_gold_fp_optimize(args):
    result = optimize_gold_false_positives(
        multidate_summary_path=args.multidate_summary,
        classifier_config_path=args.classifier_config,
        classifier_run_dir=args.classifier_run_dir,
        points_geojson=args.points,
        output_dir=args.output_dir,
        detector_thresholds=args.detector_thresholds,
        classifier_thresholds=args.classifier_thresholds,
        max_boxes_per_image_options=args.max_boxes_per_image_options,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_retinanet_train(args):
    result = train_retinanet(
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        run_name=args.run_name,
        backbone=args.backbone,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_retinanet_evaluate(args):
    result = evaluate_retinanet(
        config_path=args.config,
        weights_path=args.weights,
        split=args.split,
        score_threshold=args.threshold,
        run_name=args.run_name,
        backbone=args.backbone,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mineral prospectivity YOLO pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser("preprocess")
    preprocess_parser.add_argument("--config", required=True)
    preprocess_parser.set_defaults(func=command_preprocess)

    labels_parser = subparsers.add_parser("labels")
    labels_parser.add_argument("--config", required=True)
    labels_parser.set_defaults(func=command_labels)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", required=True)
    train_parser.set_defaults(func=command_train)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--config", required=True)
    predict_parser.add_argument("--source")
    predict_parser.add_argument("--weights")
    predict_parser.add_argument("--conf", type=float)
    predict_parser.add_argument("--imgsz", type=int)
    predict_parser.add_argument("--augment", action="store_true")
    predict_parser.set_defaults(func=command_predict)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--config", required=True)
    evaluate_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    evaluate_parser.add_argument("--weights")
    evaluate_parser.add_argument("--conf", type=float)
    evaluate_parser.add_argument("--imgsz", type=int)
    evaluate_parser.add_argument("--augment", action="store_true")
    evaluate_parser.add_argument("--no-save-predictions", action="store_true")
    evaluate_parser.set_defaults(func=command_evaluate)

    optimize_parser = subparsers.add_parser("optimize-inference")
    optimize_parser.add_argument("--config", required=True)
    optimize_parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    optimize_parser.add_argument("--weights")
    optimize_parser.add_argument("--iou-match", type=float, default=0.5)
    optimize_parser.add_argument("--min-conf", type=float, default=0.001)
    optimize_parser.add_argument("--threshold-step", type=float, default=0.025)
    optimize_parser.add_argument("--imgsz", type=int)
    optimize_parser.add_argument("--augment", action="store_true")
    optimize_parser.add_argument("--fixed-threshold", type=float)
    optimize_parser.set_defaults(func=command_optimize_inference)

    export_examples_parser = subparsers.add_parser("export-examples")
    export_examples_parser.add_argument("--config", required=True)
    export_examples_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    export_examples_parser.add_argument("--limit", type=int, default=4)
    export_examples_parser.add_argument("--output-dir")
    export_examples_parser.add_argument("--docx")
    export_examples_parser.add_argument("--configs-dir")
    export_examples_parser.set_defaults(func=command_export_examples)

    export_report_parser = subparsers.add_parser("export-russian-report")
    export_report_parser.add_argument("--config", required=True)
    export_report_parser.add_argument("--merge-summary", required=True)
    export_report_parser.add_argument("--examples-dir", required=True)
    export_report_parser.add_argument("--output-docx", required=True)
    export_report_parser.set_defaults(func=command_export_russian_report)

    export_teacher_report_parser = subparsers.add_parser("export-teacher-update-report")
    export_teacher_report_parser.add_argument("--config", required=True)
    export_teacher_report_parser.add_argument("--merge-summary", required=True)
    export_teacher_report_parser.add_argument("--base-metrics", required=True)
    export_teacher_report_parser.add_argument("--crossval-summary", required=True)
    export_teacher_report_parser.add_argument("--feature-benchmark-summary", required=True)
    export_teacher_report_parser.add_argument("--ensemble-metrics", required=True)
    export_teacher_report_parser.add_argument("--examples-dir", required=True)
    export_teacher_report_parser.add_argument("--output-dir", required=True)
    export_teacher_report_parser.set_defaults(func=command_export_teacher_update_report)

    export_gold_report_parser = subparsers.add_parser("export-gold-strict-report")
    export_gold_report_parser.add_argument("--strict-summary", required=True)
    export_gold_report_parser.add_argument("--raw-summary", required=True)
    export_gold_report_parser.add_argument("--points-geojson", required=True)
    export_gold_report_parser.add_argument("--xlsx", required=True)
    export_gold_report_parser.add_argument("--output-dir", required=True)
    export_gold_report_parser.add_argument("--example-point-ids", nargs="*", default=None)
    export_gold_report_parser.set_defaults(func=command_export_gold_strict_report)

    crossval_parser = subparsers.add_parser("crossval-splits")
    crossval_parser.add_argument("--config", required=True)
    crossval_parser.add_argument("--n-splits", type=int, default=5)
    crossval_parser.set_defaults(func=command_crossval_splits)

    crossval_train_parser = subparsers.add_parser("crossval-train")
    crossval_train_parser.add_argument("--config", required=True)
    crossval_train_parser.add_argument("--n-splits", type=int, default=5)
    crossval_train_parser.add_argument("--epochs", type=int)
    crossval_train_parser.add_argument("--imgsz", type=int)
    crossval_train_parser.add_argument("--batch", type=int)
    crossval_train_parser.set_defaults(func=command_crossval_train)

    ensemble_parser = subparsers.add_parser("ensemble-predict")
    ensemble_parser.add_argument("--config", required=True)
    ensemble_parser.add_argument("--weights", nargs="+", required=True)
    ensemble_parser.add_argument("--source")
    ensemble_parser.add_argument("--conf", type=float)
    ensemble_parser.add_argument("--imgsz", type=int)
    ensemble_parser.add_argument("--augment", action="store_true")
    ensemble_parser.add_argument("--ensemble-iou", type=float, default=0.5)
    ensemble_parser.add_argument("--min-votes", type=int, default=1)
    ensemble_parser.set_defaults(func=command_ensemble_predict)

    ensemble_eval_parser = subparsers.add_parser("ensemble-evaluate")
    ensemble_eval_parser.add_argument("--config", required=True)
    ensemble_eval_parser.add_argument("--weights", nargs="+", required=True)
    ensemble_eval_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    ensemble_eval_parser.add_argument("--source")
    ensemble_eval_parser.add_argument("--conf", type=float)
    ensemble_eval_parser.add_argument("--imgsz", type=int)
    ensemble_eval_parser.add_argument("--augment", action="store_true")
    ensemble_eval_parser.add_argument("--ensemble-iou", type=float, default=0.5)
    ensemble_eval_parser.add_argument("--min-votes", type=int, default=1)
    ensemble_eval_parser.add_argument("--iou-match", type=float, default=0.5)
    ensemble_eval_parser.set_defaults(func=command_ensemble_evaluate)

    ensemble_eval_dirs_parser = subparsers.add_parser("ensemble-evaluate-dirs")
    ensemble_eval_dirs_parser.add_argument("--config", required=True)
    ensemble_eval_dirs_parser.add_argument("--prediction-dirs", nargs="+", required=True)
    ensemble_eval_dirs_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    ensemble_eval_dirs_parser.add_argument("--ensemble-iou", type=float, default=0.5)
    ensemble_eval_dirs_parser.add_argument("--min-votes", type=int, default=1)
    ensemble_eval_dirs_parser.add_argument("--confidence-threshold", type=float, default=0.0)
    ensemble_eval_dirs_parser.add_argument("--iou-match", type=float, default=0.5)
    ensemble_eval_dirs_parser.add_argument("--output-name", default="ensemble_predict_dirs")
    ensemble_eval_dirs_parser.set_defaults(func=command_ensemble_evaluate_dirs)

    import_parser = subparsers.add_parser("import-sentinel2")
    import_parser.add_argument("--safe-dir", required=True)
    import_parser.add_argument("--output", required=True)
    import_parser.set_defaults(func=command_import_sentinel2)

    search_stac_parser = subparsers.add_parser("search-sentinel2-stac")
    search_stac_parser.add_argument("--bbox", nargs=4, type=float, required=True)
    search_stac_parser.add_argument("--date-start", required=True)
    search_stac_parser.add_argument("--date-end", required=True)
    search_stac_parser.add_argument("--limit", type=int, default=20)
    search_stac_parser.add_argument("--cloud-max", type=float)
    search_stac_parser.add_argument("--collection", default="sentinel-2-l2a")
    search_stac_parser.set_defaults(func=command_search_sentinel2_stac)

    import_stac_parser = subparsers.add_parser("import-sentinel2-stac")
    import_stac_parser.add_argument("--item-id", required=True)
    import_stac_parser.add_argument("--output", required=True)
    import_stac_parser.add_argument("--collection", default="sentinel-2-l2a")
    import_stac_parser.add_argument("--clip-bbox", nargs=4, type=float)
    import_stac_parser.set_defaults(func=command_import_sentinel2_stac)

    merge_parser = subparsers.add_parser("merge-datasets")
    merge_parser.add_argument("--configs", nargs="+", required=True)
    merge_parser.add_argument("--output-dir", required=True)
    merge_parser.add_argument("--project-name", required=True)
    merge_parser.add_argument("--train-negative-ratio", type=float)
    merge_parser.add_argument("--train-positive-repeat", type=int, default=1)
    merge_parser.set_defaults(func=command_merge_datasets)

    benchmark_parser = subparsers.add_parser("benchmark-feature-sets")
    benchmark_parser.add_argument("--config", required=True)
    benchmark_parser.add_argument("--candidates")
    benchmark_parser.add_argument("--output-root")
    benchmark_parser.add_argument("--epochs", type=int)
    benchmark_parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    benchmark_parser.set_defaults(func=command_feature_benchmark)

    classifier_train_parser = subparsers.add_parser("tile-classifier-train")
    classifier_train_parser.add_argument("--config", required=True)
    classifier_train_parser.add_argument("--backbone", default="resnet18")
    classifier_train_parser.add_argument("--epochs", type=int, default=8)
    classifier_train_parser.add_argument("--batch", type=int, default=32)
    classifier_train_parser.add_argument("--imgsz", type=int, default=224)
    classifier_train_parser.add_argument("--lr", type=float, default=3e-4)
    classifier_train_parser.add_argument("--run-name")
    classifier_train_parser.set_defaults(func=command_tile_classifier_train)

    classifier_gate_parser = subparsers.add_parser("tile-classifier-gate")
    classifier_gate_parser.add_argument("--config", required=True)
    classifier_gate_parser.add_argument("--classifier-run-dir", required=True)
    classifier_gate_parser.add_argument("--detector-prediction-dir", required=True)
    classifier_gate_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    classifier_gate_parser.add_argument("--threshold", type=float)
    classifier_gate_parser.set_defaults(func=command_tile_classifier_gate)

    classifier_predict_parser = subparsers.add_parser("tile-classifier-predict-source")
    classifier_predict_parser.add_argument("--config", required=True)
    classifier_predict_parser.add_argument("--classifier-run-dir", required=True)
    classifier_predict_parser.add_argument("--source-dir", required=True)
    classifier_predict_parser.add_argument("--output-json")
    classifier_predict_parser.add_argument("--batch", type=int, default=64)
    classifier_predict_parser.set_defaults(func=command_tile_classifier_predict_source)

    faster_train_parser = subparsers.add_parser("faster-rcnn-train")
    faster_train_parser.add_argument("--config", required=True)
    faster_train_parser.add_argument("--epochs", type=int, default=8)
    faster_train_parser.add_argument("--batch", type=int, default=2)
    faster_train_parser.add_argument("--lr", type=float, default=1e-4)
    faster_train_parser.add_argument("--run-name")
    faster_train_parser.add_argument(
        "--backbone",
        default="resnet50_fpn_v2",
        choices=["resnet50_fpn_v2", "mobilenet_v3_large_320_fpn"],
    )
    faster_train_parser.set_defaults(func=command_faster_rcnn_train)

    faster_eval_parser = subparsers.add_parser("faster-rcnn-evaluate")
    faster_eval_parser.add_argument("--config", required=True)
    faster_eval_parser.add_argument("--weights", required=True)
    faster_eval_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    faster_eval_parser.add_argument("--threshold", type=float, default=0.5)
    faster_eval_parser.add_argument("--run-name")
    faster_eval_parser.add_argument(
        "--backbone",
        choices=["resnet50_fpn_v2", "mobilenet_v3_large_320_fpn"],
    )
    faster_eval_parser.set_defaults(func=command_faster_rcnn_evaluate)

    gold_extract_parser = subparsers.add_parser("gold-blind-extract")
    gold_extract_parser.add_argument("--xlsx", required=True)
    gold_extract_parser.add_argument("--output", required=True)
    gold_extract_parser.add_argument("--au-threshold", type=float, default=0.1)
    gold_extract_parser.add_argument("--grid-deg", type=float, default=0.15)
    gold_extract_parser.set_defaults(func=command_gold_blind_extract)

    gold_eval_parser = subparsers.add_parser("gold-blind-evaluate")
    gold_eval_parser.add_argument("--config", required=True)
    gold_eval_parser.add_argument("--points", required=True)
    gold_eval_parser.add_argument("--prediction-dir", required=True)
    gold_eval_parser.add_argument("--output-json")
    gold_eval_parser.add_argument("--output-geojson")
    gold_eval_parser.set_defaults(func=command_gold_blind_evaluate)

    gold_multidate_eval_parser = subparsers.add_parser("gold-multidate-evaluate")
    gold_multidate_eval_parser.add_argument("--configs", nargs="+", required=True)
    gold_multidate_eval_parser.add_argument("--points", required=True)
    gold_multidate_eval_parser.add_argument("--weights")
    gold_multidate_eval_parser.add_argument("--conf", type=float, default=0.05)
    gold_multidate_eval_parser.add_argument("--imgsz", type=int)
    gold_multidate_eval_parser.add_argument("--augment", action="store_true")
    gold_multidate_eval_parser.add_argument("--output-dir")
    gold_multidate_eval_parser.add_argument("--predictor", default="yolo", choices=["yolo", "faster_rcnn", "retinanet"])
    gold_multidate_eval_parser.add_argument("--backbone")
    gold_multidate_eval_parser.set_defaults(func=command_gold_multidate_evaluate)

    gold_fp_optimize_parser = subparsers.add_parser("gold-fp-optimize")
    gold_fp_optimize_parser.add_argument("--multidate-summary", required=True)
    gold_fp_optimize_parser.add_argument("--classifier-config", required=True)
    gold_fp_optimize_parser.add_argument("--classifier-run-dir", required=True)
    gold_fp_optimize_parser.add_argument("--points", required=True)
    gold_fp_optimize_parser.add_argument("--output-dir", required=True)
    gold_fp_optimize_parser.add_argument("--detector-thresholds", nargs="+", type=float, required=True)
    gold_fp_optimize_parser.add_argument("--classifier-thresholds", nargs="+", type=float, required=True)
    gold_fp_optimize_parser.add_argument("--max-boxes-per-image-options", nargs="+", type=int, default=[0])
    gold_fp_optimize_parser.set_defaults(func=command_gold_fp_optimize)

    retinanet_train_parser = subparsers.add_parser("retinanet-train")
    retinanet_train_parser.add_argument("--config", required=True)
    retinanet_train_parser.add_argument("--epochs", type=int, default=8)
    retinanet_train_parser.add_argument("--batch", type=int, default=2)
    retinanet_train_parser.add_argument("--lr", type=float, default=1e-4)
    retinanet_train_parser.add_argument("--run-name")
    retinanet_train_parser.add_argument("--backbone", default="resnet50_fpn_v2", choices=["resnet50_fpn_v2"])
    retinanet_train_parser.set_defaults(func=command_retinanet_train)

    retinanet_eval_parser = subparsers.add_parser("retinanet-evaluate")
    retinanet_eval_parser.add_argument("--config", required=True)
    retinanet_eval_parser.add_argument("--weights", required=True)
    retinanet_eval_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    retinanet_eval_parser.add_argument("--threshold", type=float, default=0.5)
    retinanet_eval_parser.add_argument("--run-name")
    retinanet_eval_parser.add_argument("--backbone", choices=["resnet50_fpn_v2"])
    retinanet_eval_parser.set_defaults(func=command_retinanet_evaluate)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
