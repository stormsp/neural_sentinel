from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from .config import load_config, resolve_path
from .evaluate import run_evaluation
from .labels import split_dataset, write_yolo_labels
from .preprocess import run_preprocess, tile_feature_stack
from .train import run_training


def _load_candidates(config: dict[str, Any], candidates_path: str | None) -> list[dict[str, Any]]:
    if candidates_path:
        path = resolve_path(config, candidates_path)
        if path is None or not path.exists():
            raise FileNotFoundError(f"Feature benchmark candidates not found: {candidates_path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    else:
        data = config.get("preprocessing", {}).get("feature_benchmark", {}).get("render_channel_sets", [])

    if not isinstance(data, list) or not data:
        raise ValueError("Feature benchmark candidates must be a non-empty YAML list.")
    return data


def run_feature_benchmark(
    base_config_path: str,
    output_root: str | None = None,
    candidates_path: str | None = None,
    epochs: int | None = None,
    split: str = "val",
) -> dict[str, Any]:
    base_config = load_config(base_config_path)
    candidates = _load_candidates(base_config, candidates_path)

    default_root = f"../outputs/{base_config['project']['name']}_feature_benchmark"
    benchmark_root = resolve_path(base_config, output_root or default_root)
    if benchmark_root is None:
        raise ValueError("Unable to resolve benchmark output root.")
    benchmark_root.mkdir(parents=True, exist_ok=True)
    temp_config_dir = benchmark_root / "configs"
    temp_config_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for candidate in candidates:
        name = str(candidate["name"])
        render_channels = list(candidate["render_channels"])

        cfg = copy.deepcopy(base_config)
        cfg["project"]["name"] = f"{base_config['project']['name']}_{name}"
        cfg["project"]["output_dir"] = str((benchmark_root / name).resolve())
        raster_path = resolve_path(base_config, cfg["data"].get("raster_path"))
        labels_path = resolve_path(base_config, cfg["data"].get("labels_path"))
        model_path = resolve_path(base_config, cfg.get("training", {}).get("model"))
        if raster_path is not None:
            cfg["data"]["raster_path"] = str(raster_path)
        if labels_path is not None:
            cfg["data"]["labels_path"] = str(labels_path)
        if model_path is not None:
            cfg.setdefault("training", {})["model"] = str(model_path)
        cfg["preprocessing"]["render_channels"] = render_channels
        if "indices" in candidate:
            cfg["preprocessing"]["indices"] = candidate["indices"]
        if "auto_features" in candidate:
            cfg["preprocessing"]["auto_features"] = candidate["auto_features"]
        if "pca_feature_sets" in candidate:
            cfg["preprocessing"]["pca_feature_sets"] = candidate["pca_feature_sets"]
        if epochs is not None:
            cfg.setdefault("training", {})["epochs"] = int(epochs)

        temp_config_path = temp_config_dir / f"{name}.yaml"
        with temp_config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)

        runtime_cfg = load_config(temp_config_path)
        preprocess_result = run_preprocess(runtime_cfg)
        output_dir = resolve_path(runtime_cfg, runtime_cfg["project"]["output_dir"])
        assert output_dir is not None
        stack_path = output_dir / "feature_stack.tif"
        tiles = tile_feature_stack(runtime_cfg, stack_path)
        label_stats = write_yolo_labels(runtime_cfg, tiles)
        split_stats = split_dataset(runtime_cfg, tiles)

        train_result = run_training(runtime_cfg)
        eval_result = run_evaluation(runtime_cfg, split=split, save_predictions=False)

        result = {
            "name": name,
            "config": str(temp_config_path),
            "render_channels": render_channels,
            "preprocess": preprocess_result,
            "labels": label_stats,
            "splits": split_stats,
            "train": train_result,
            "evaluation": eval_result,
        }
        results.append(result)

    ranked = sorted(
        results,
        key=lambda item: (
            item["evaluation"]["metrics"].get("map50") or 0.0,
            item["evaluation"]["metrics"].get("map50_95") or 0.0,
            item["evaluation"]["metrics"].get("recall") or 0.0,
        ),
        reverse=True,
    )

    summary = {
        "base_config": str(Path(base_config_path)),
        "benchmark_root": str(benchmark_root),
        "split": split,
        "epochs": epochs,
        "results": ranked,
        "best": ranked[0] if ranked else None,
    }
    (benchmark_root / "feature_benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
