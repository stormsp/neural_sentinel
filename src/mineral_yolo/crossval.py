from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

from .config import resolve_path


def _split_into_folds(items: list[str], n_splits: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    folds = [[] for _ in range(n_splits)]
    for idx, item in enumerate(items):
        folds[idx % n_splits].append(item)
    return folds


def generate_crossval_splits(config: dict[str, Any], n_splits: int = 5) -> dict[str, Any]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None

    image_all = output_dir / "tiles" / "images" / "all"
    label_all = output_dir / "tiles" / "labels" / "all"
    if not image_all.exists() or not label_all.exists():
        raise FileNotFoundError("Expected tiled images/labels in output_dir/tiles/.../all")

    tile_ids = sorted(path.stem for path in image_all.glob("*.png"))
    positive_ids = {
        path.stem
        for path in label_all.glob("*.txt")
        if path.read_text(encoding="utf-8").strip()
    }
    negative_ids = [tile_id for tile_id in tile_ids if tile_id not in positive_ids]

    seed = int(config.get("labels", {}).get("random_seed", 42))
    pos_folds = _split_into_folds(sorted(positive_ids), n_splits=n_splits, seed=seed)
    neg_folds = _split_into_folds(negative_ids, n_splits=n_splits, seed=seed + 1)

    crossval_root = output_dir / "crossval"
    crossval_root.mkdir(parents=True, exist_ok=True)
    fold_summaries: list[dict[str, Any]] = []

    for fold_idx in range(n_splits):
        fold_name = f"fold_{fold_idx + 1}"
        fold_root = crossval_root / fold_name
        train_ids = []
        val_ids = []
        for idx in range(n_splits):
            ids = pos_folds[idx] + neg_folds[idx]
            if idx == fold_idx:
                val_ids.extend(ids)
            else:
                train_ids.extend(ids)

        for split, ids in {"train": train_ids, "val": val_ids}.items():
            image_dir = fold_root / "tiles" / "images" / split
            label_dir = fold_root / "tiles" / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for tile_id in ids:
                shutil.copy2(image_all / f"{tile_id}.png", image_dir / f"{tile_id}.png")
                shutil.copy2(label_all / f"{tile_id}.txt", label_dir / f"{tile_id}.txt")

        dataset_yaml = fold_root / "dataset.yaml"
        dataset_yaml.write_text(
            "\n".join(
                [
                    f"path: {fold_root.as_posix()}",
                    "train: tiles/images/train",
                    "val: tiles/images/val",
                    f"names: {json.dumps(config['project']['class_names'], ensure_ascii=False)}",
                ]
            ),
            encoding="utf-8",
        )

        fold_summary = {
            "fold": fold_name,
            "train_tiles": len(train_ids),
            "val_tiles": len(val_ids),
            "train_positive": sum(1 for tile_id in train_ids if tile_id in positive_ids),
            "val_positive": sum(1 for tile_id in val_ids if tile_id in positive_ids),
            "dataset_yaml": str(dataset_yaml),
        }
        fold_summaries.append(fold_summary)

    summary = {
        "n_splits": n_splits,
        "tiles_total": len(tile_ids),
        "positive_tiles": len(positive_ids),
        "negative_tiles": len(negative_ids),
        "folds": fold_summaries,
    }
    (crossval_root / "crossval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
