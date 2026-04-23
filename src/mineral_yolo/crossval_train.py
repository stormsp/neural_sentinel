from __future__ import annotations

import copy
import json
import statistics
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .crossval import generate_crossval_splits
from .evaluate import run_evaluation
from .train import run_training


def _mean_std(values: list[float | None]) -> dict[str, float | None]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"mean": None, "std": None}
    if len(clean) == 1:
        return {"mean": clean[0], "std": 0.0}
    return {"mean": statistics.mean(clean), "std": statistics.pstdev(clean)}


def run_crossval_training(
    config_path: str | Path,
    n_splits: int = 5,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
) -> dict[str, Any]:
    base_config = load_config(config_path)
    output_dir = resolve_path(base_config, base_config["project"]["output_dir"])
    assert output_dir is not None

    crossval_root = output_dir / "crossval"
    summary_path = crossval_root / "crossval_summary.json"
    if not summary_path.exists():
        generate_crossval_splits(base_config, n_splits=n_splits)

    crossval_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    folds = crossval_summary["folds"]

    fold_results: list[dict[str, Any]] = []
    for fold in folds:
        fold_root = Path(fold["dataset_yaml"]).parent
        fold_config = copy.deepcopy(base_config)
        fold_config["project"] = dict(fold_config["project"])
        fold_config["project"]["output_dir"] = str(fold_root)
        fold_config["training"] = dict(fold_config["training"])
        if epochs is not None:
            fold_config["training"]["epochs"] = int(epochs)
        if imgsz is not None:
            fold_config["training"]["imgsz"] = int(imgsz)
        if batch is not None:
            fold_config["training"]["batch"] = int(batch)

        train_result = run_training(fold_config)
        eval_result = run_evaluation(
            fold_config,
            split="val",
            weights=train_result["best_weights"],
            save_predictions=False,
        )
        fold_results.append(
            {
                "fold": fold["fold"],
                "train": train_result,
                "evaluation": eval_result,
            }
        )

    metric_names = ["precision", "recall", "map50", "map50_95"]
    aggregate = {
        metric_name: _mean_std(
            [fold_result["evaluation"]["metrics"].get(metric_name) for fold_result in fold_results]
        )
        for metric_name in metric_names
    }
    summary = {
        "config": str(Path(config_path)),
        "n_splits": len(fold_results),
        "folds": fold_results,
        "aggregate_metrics": aggregate,
    }
    output_path = crossval_root / "crossval_train_summary.json"
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
