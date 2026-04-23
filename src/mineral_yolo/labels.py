from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import box

from .config import resolve_path
from .preprocess import TileRecord


def _reset_directory(dir_path: Path, pattern: str) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    for path in dir_path.glob(pattern):
        if path.is_file():
            path.unlink()


def _split_ids_stratified(
    tile_ids: list[str],
    positive_ids: set[str],
    train_split: float,
    val_split: float,
    random_seed: int,
) -> dict[str, list[str]]:
    rng = random.Random(random_seed)

    positives = [tile_id for tile_id in tile_ids if tile_id in positive_ids]
    negatives = [tile_id for tile_id in tile_ids if tile_id not in positive_ids]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    def split_group(items: list[str]) -> tuple[list[str], list[str], list[str]]:
        n = len(items)
        train_end = int(n * train_split)
        val_end = train_end + int(n * val_split)

        if n >= 3:
            train_end = max(1, min(train_end, n - 2))
            val_end = max(train_end + 1, min(val_end, n - 1))

        return items[:train_end], items[train_end:val_end], items[val_end:]

    pos_train, pos_val, pos_test = split_group(positives)
    neg_train, neg_val, neg_test = split_group(negatives)

    split_map = {
        "train": pos_train + neg_train,
        "val": pos_val + neg_val,
        "test": pos_test + neg_test,
    }
    for ids in split_map.values():
        rng.shuffle(ids)
    return split_map


def load_labels(config: dict[str, Any], target_crs: str) -> gpd.GeoDataFrame:
    labels_path = resolve_path(config, config["data"]["labels_path"])
    if labels_path is None:
        raise ValueError("data.labels_path is required")

    gdf = gpd.read_file(labels_path)
    source_crs = config["labels"].get("source_crs")
    if source_crs and gdf.crs is None:
        gdf = gdf.set_crs(source_crs)
    if gdf.crs is None:
        raise ValueError("Label layer has no CRS. Set labels.source_crs in config.")

    filt = config["data"].get("label_filter", {})
    field = filt.get("field")
    allowed_values = filt.get("allowed_values") or []
    if field and allowed_values:
        gdf = gdf[gdf[field].isin(allowed_values)].copy()

    buffer_m = float(config["labels"].get("point_buffer_meters", 300))
    gdf = gdf.to_crs(target_crs)

    if buffer_m > 0:
        if gdf.crs and gdf.crs.is_geographic:
            projected_crs = gdf.estimate_utm_crs()
            if projected_crs is None:
                raise ValueError("Could not estimate a projected CRS for point buffering.")
            gdf_projected = gdf.to_crs(projected_crs)
            gdf_projected["geometry"] = gdf_projected.geometry.apply(
                lambda geom: geom.buffer(buffer_m) if geom.geom_type == "Point" else geom
            )
            gdf = gdf_projected.to_crs(target_crs)
        else:
            gdf["geometry"] = gdf.geometry.apply(
                lambda geom: geom.buffer(buffer_m) if geom.geom_type == "Point" else geom
            )

    return gdf


def _bbox_to_yolo(tile_bounds: tuple[float, float, float, float], geom_bounds, tile_size: int):
    tile_minx, tile_miny, tile_maxx, tile_maxy = tile_bounds
    minx, miny, maxx, maxy = geom_bounds

    x_center = ((minx + maxx) / 2 - tile_minx) / (tile_maxx - tile_minx)
    y_center = 1 - (((miny + maxy) / 2 - tile_miny) / (tile_maxy - tile_miny))
    width = (maxx - minx) / (tile_maxx - tile_minx)
    height = (maxy - miny) / (tile_maxy - tile_miny)
    return x_center, y_center, width, height


def write_yolo_labels(config: dict[str, Any], tiles: list[TileRecord]) -> dict[str, int]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    labels_dir = output_dir / "tiles" / "labels" / "all"
    _reset_directory(labels_dir, "*.txt")

    stack_path = output_dir / "feature_stack.tif"
    import rasterio

    with rasterio.open(stack_path) as ds:
        gdf = load_labels(config, ds.crs.to_string())

    target_class_id = int(config["labels"].get("target_class_id", 0))
    min_bbox_pixels = int(config["labels"].get("min_bbox_pixels", 12))
    min_area_ratio = float(config["labels"].get("min_intersection_area_ratio", 0.05))

    tiles_with_objects = 0
    total_boxes = 0

    for tile in tiles:
        tile_geom = box(*tile.bounds)
        matches = gdf[gdf.intersects(tile_geom)]
        lines: list[str] = []

        for _, row in matches.iterrows():
            inter = row.geometry.intersection(tile_geom)
            if inter.is_empty:
                continue

            if inter.area / max(row.geometry.area, 1e-6) < min_area_ratio:
                continue

            x_center, y_center, width, height = _bbox_to_yolo(tile.bounds, inter.bounds, tile.width)
            if width * tile.width < min_bbox_pixels or height * tile.height < min_bbox_pixels:
                continue

            lines.append(
                f"{target_class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        label_path = labels_dir / f"{tile.tile_id}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

        if lines:
            tiles_with_objects += 1
            total_boxes += len(lines)

    return {
        "tiles_total": len(tiles),
        "tiles_with_objects": tiles_with_objects,
        "boxes_total": total_boxes,
    }


def split_dataset(config: dict[str, Any], tiles: list[TileRecord]) -> dict[str, int]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None

    image_all = output_dir / "tiles" / "images" / "all"
    label_all = output_dir / "tiles" / "labels" / "all"

    tile_ids = [tile.tile_id for tile in tiles]
    positive_ids = {
        path.stem
        for path in label_all.glob("*.txt")
        if path.read_text(encoding="utf-8").strip()
    }
    split_map = _split_ids_stratified(
        tile_ids=tile_ids,
        positive_ids=positive_ids,
        train_split=float(config["labels"].get("train_split", 0.8)),
        val_split=float(config["labels"].get("val_split", 0.1)),
        random_seed=int(config["labels"].get("random_seed", 42)),
    )

    for split, ids in split_map.items():
        image_dir = output_dir / "tiles" / "images" / split
        label_dir = output_dir / "tiles" / "labels" / split
        _reset_directory(image_dir, "*.png")
        _reset_directory(label_dir, "*.txt")

        for tile_id in ids:
            shutil.copy2(image_all / f"{tile_id}.png", image_dir / f"{tile_id}.png")
            shutil.copy2(label_all / f"{tile_id}.txt", label_dir / f"{tile_id}.txt")

    dataset_yaml = output_dir / "dataset.yaml"
    class_names = config["project"]["class_names"]
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {output_dir.as_posix()}",
                "train: tiles/images/train",
                "val: tiles/images/val",
                "test: tiles/images/test",
                f"names: {json.dumps(class_names, ensure_ascii=False)}",
            ]
        ),
        encoding="utf-8",
    )

    return {split: len(ids) for split, ids in split_map.items()}
