from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .labels import _split_ids_stratified


def _copy_scene_tiles(scene_output_dir: Path, merged_output_dir: Path, scene_prefix: str) -> int:
    src_images = scene_output_dir / "tiles" / "images" / "all"
    src_labels = scene_output_dir / "tiles" / "labels" / "all"
    if not src_images.exists() or not src_labels.exists():
        raise FileNotFoundError(
            f"Scene output is missing prepared tiles: {scene_output_dir}"
        )

    dst_images = merged_output_dir / "tiles" / "images" / "all"
    dst_labels = merged_output_dir / "tiles" / "labels" / "all"
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    for image_path in sorted(src_images.glob("*.png")):
        label_path = src_labels / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue

        merged_name = f"{scene_prefix}__{image_path.stem}"
        shutil.copy2(image_path, dst_images / f"{merged_name}.png")
        shutil.copy2(label_path, dst_labels / f"{merged_name}.txt")
        copied += 1

    return copied


def _split_merged_dataset(
    merged_output_dir: Path,
    class_names: list[str],
    random_seed: int,
    train_split: float,
    val_split: float,
    train_negative_ratio: float | None = None,
    train_positive_repeat: int = 1,
) -> dict[str, int]:
    image_all = merged_output_dir / "tiles" / "images" / "all"
    label_all = merged_output_dir / "tiles" / "labels" / "all"

    tile_ids = sorted(p.stem for p in image_all.glob("*.png"))
    positive_ids = {
        path.stem
        for path in label_all.glob("*.txt")
        if path.read_text(encoding="utf-8").strip()
    }
    split_map = _split_ids_stratified(
        tile_ids=tile_ids,
        positive_ids=positive_ids,
        train_split=train_split,
        val_split=val_split,
        random_seed=random_seed,
    )

    if train_negative_ratio is not None:
        train_ids = list(split_map["train"])
        train_positive_ids = [tile_id for tile_id in train_ids if tile_id in positive_ids]
        train_negative_ids = [tile_id for tile_id in train_ids if tile_id not in positive_ids]
        max_negatives = int(len(train_positive_ids) * train_negative_ratio)
        if max_negatives > 0 and len(train_negative_ids) > max_negatives:
            rng = random.Random(random_seed)
            train_negative_ids = sorted(rng.sample(train_negative_ids, max_negatives))
        split_map["train"] = sorted(train_positive_ids + train_negative_ids)

    for split, ids in split_map.items():
        image_dir = merged_output_dir / "tiles" / "images" / split
        label_dir = merged_output_dir / "tiles" / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for tile_id in ids:
            shutil.copy2(image_all / f"{tile_id}.png", image_dir / f"{tile_id}.png")
            shutil.copy2(label_all / f"{tile_id}.txt", label_dir / f"{tile_id}.txt")

            if split == "train" and tile_id in positive_ids and train_positive_repeat > 1:
                for replica_index in range(1, train_positive_repeat):
                    replica_name = f"{tile_id}__rep{replica_index}"
                    shutil.copy2(image_all / f"{tile_id}.png", image_dir / f"{replica_name}.png")
                    shutil.copy2(label_all / f"{tile_id}.txt", label_dir / f"{replica_name}.txt")

    dataset_yaml = merged_output_dir / "dataset.yaml"
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {merged_output_dir.as_posix()}",
                "train: tiles/images/train",
                "val: tiles/images/val",
                "test: tiles/images/test",
                f"names: {json.dumps(class_names, ensure_ascii=False)}",
            ]
        ),
        encoding="utf-8",
    )

    split_counts: dict[str, int] = {}
    for split, ids in split_map.items():
        count = len(ids)
        if split == "train":
            positive_count = sum(1 for tile_id in ids if tile_id in positive_ids)
            count += positive_count * max(train_positive_repeat - 1, 0)
        split_counts[split] = count
    return split_counts


def merge_processed_datasets(
    config_paths: list[str],
    output_dir: str,
    project_name: str,
    train_negative_ratio: float | None = None,
    train_positive_repeat: int = 1,
) -> dict[str, Any]:
    if not config_paths:
        raise ValueError("At least one config path is required for merging.")

    configs = [load_config(path) for path in config_paths]
    base_config = configs[0]
    class_names = list(base_config["project"]["class_names"])
    labels_cfg = base_config["labels"]

    merged_output_dir = resolve_path(base_config, output_dir)
    if merged_output_dir is None:
        raise ValueError("output_dir is required")

    if merged_output_dir.exists():
        shutil.rmtree(merged_output_dir)
    merged_output_dir.mkdir(parents=True, exist_ok=True)

    scene_stats: list[dict[str, Any]] = []
    total_copied = 0

    for cfg, cfg_path in zip(configs, config_paths):
        scene_output_dir = resolve_path(cfg, cfg["project"]["output_dir"])
        assert scene_output_dir is not None
        scene_prefix = Path(cfg_path).stem
        copied = _copy_scene_tiles(scene_output_dir, merged_output_dir, scene_prefix)
        total_copied += copied
        scene_stats.append(
            {
                "config": str(Path(cfg_path)),
                "scene_prefix": scene_prefix,
                "source_output_dir": str(scene_output_dir),
                "tiles_copied": copied,
            }
        )

    split_stats = _split_merged_dataset(
        merged_output_dir=merged_output_dir,
        class_names=class_names,
        random_seed=int(labels_cfg.get("random_seed", 42)),
        train_split=float(labels_cfg.get("train_split", 0.8)),
        val_split=float(labels_cfg.get("val_split", 0.1)),
        train_negative_ratio=train_negative_ratio,
        train_positive_repeat=train_positive_repeat,
    )

    summary = {
        "project_name": project_name,
        "output_dir": str(merged_output_dir),
        "tiles_total": total_copied,
        "splits": split_stats,
        "train_negative_ratio": train_negative_ratio,
        "train_positive_repeat": train_positive_repeat,
        "scenes": scene_stats,
    }
    (merged_output_dir / "merge_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
