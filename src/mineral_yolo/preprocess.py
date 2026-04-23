from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from .config import resolve_path
from .indices import (
    ComputedFeature,
    compute_auto_engineered_features,
    compute_indices,
    compute_pca_feature_sets,
    compute_pca_features,
)


def _reset_directory(dir_path: Path, pattern: str) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    for path in dir_path.glob(pattern):
        if path.is_file():
            path.unlink()


@dataclass
class TileRecord:
    tile_id: str
    image_path: Path
    bounds: tuple[float, float, float, float]
    row_off: int
    col_off: int
    width: int
    height: int


def _iter_offsets(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]

    offsets = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def _normalize_uint8(arr: np.ndarray, sample_stride: int = 1) -> np.ndarray:
    arr = arr.astype(np.float32)
    percentile_source = arr
    if sample_stride > 1:
        percentile_source = arr[::sample_stride, ::sample_stride]
    low = np.nanpercentile(percentile_source, 2)
    high = np.nanpercentile(percentile_source, 98)
    if high <= low:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = np.clip((arr - low) / (high - low), 0, 1)
    return (arr * 255).astype(np.uint8)


def load_named_bands(dataset: rasterio.DatasetReader, band_map: dict[str, int]) -> dict[str, np.ndarray]:
    return {
        name: dataset.read(index).astype(np.float32)
        for name, index in band_map.items()
    }


def _inject_auxiliary_bands(
    dataset: rasterio.DatasetReader,
    named_bands: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    cloud_cfg = config.get("preprocessing", {}).get("cloud_mask", {})
    source_band_name = cloud_cfg.get("source_band_name", "scl")
    target_name = cloud_cfg.get("feature_name", source_band_name)
    if target_name in named_bands:
        return named_bands

    descriptions = {
        (dataset.descriptions[i - 1] or f"band_{i}").lower(): i
        for i in range(1, dataset.count + 1)
    }
    band_index = descriptions.get(str(source_band_name).lower())
    if band_index is None:
        return named_bands

    named_bands = dict(named_bands)
    named_bands[target_name] = dataset.read(band_index).astype(np.float32)
    return named_bands


def _cloud_stats_from_array(mask_array: np.ndarray, excluded_values: list[int]) -> dict[str, float]:
    if mask_array.size == 0:
        return {"cloud_fraction": 0.0, "valid_pixels": 0.0}

    valid_mask = np.isfinite(mask_array)
    valid_pixels = int(valid_mask.sum())
    if valid_pixels == 0:
        return {"cloud_fraction": 0.0, "valid_pixels": 0.0}

    excluded_mask = np.isin(mask_array[valid_mask].astype(np.int32), excluded_values)
    return {
        "cloud_fraction": float(excluded_mask.mean()),
        "valid_pixels": float(valid_pixels),
    }


def build_feature_stack(config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    raster_path = resolve_path(config, config["data"]["raster_path"])
    if raster_path is None:
        raise ValueError("data.raster_path is required")

    with rasterio.open(raster_path) as ds:
        named_bands = load_named_bands(ds, config["data"]["raster_band_map"])
        named_bands = _inject_auxiliary_bands(ds, named_bands, config)
        base_stack = np.stack(list(named_bands.values()), axis=0)
        valid_mask = np.all(np.isfinite(base_stack), axis=0)

        computed: list[ComputedFeature] = []
        computed.extend(
            compute_auto_engineered_features(
                named_bands,
                config["preprocessing"].get("auto_features"),
            )
        )
        computed.extend(compute_indices(named_bands, config["preprocessing"].get("indices", [])))
        computed.extend(compute_pca_feature_sets(named_bands, config["preprocessing"].get("pca_feature_sets", [])))

        if config["preprocessing"].get("compute_pca", False):
            computed.extend(
                compute_pca_features(
                    base_stack,
                    n_components=config["preprocessing"].get("pca_components", 3),
                    valid_mask=valid_mask,
                    prefix="pca",
                )
            )

        all_features = [
            ComputedFeature(name=name, array=array)
            for name, array in named_bands.items()
        ] + computed

        stack = np.stack([f.array for f in all_features], axis=0).astype(np.float32)
        meta = ds.meta.copy()
        meta.update(count=stack.shape[0], dtype="float32")

    return stack, {"meta": meta, "feature_names": [f.name for f in all_features]}


def save_feature_stack(config: dict[str, Any], stack: np.ndarray, meta: dict[str, Any], feature_names: list[str]) -> Path:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "feature_stack.tif"

    with rasterio.open(out_path, "w", **meta) as dst:
        for i in range(stack.shape[0]):
            dst.write(stack[i], i + 1)
            dst.set_band_description(i + 1, feature_names[i])

    return out_path


def export_rgb_preview(config: dict[str, Any], named_stack_path: Path) -> Path | None:
    if not config["preprocessing"].get("export_preview_rgb", True):
        return None

    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    preview_path = output_dir / "preview_rgb.png"

    with rasterio.open(named_stack_path) as ds:
        desc_to_index = {
            (ds.descriptions[i - 1] or f"band_{i}"): i
            for i in range(1, ds.count + 1)
        }
        required = ["red", "green", "blue"]
        if not all(name in desc_to_index for name in required):
            return None

        rgb = np.dstack([
            _normalize_uint8(ds.read(desc_to_index["red"])),
            _normalize_uint8(ds.read(desc_to_index["green"])),
            _normalize_uint8(ds.read(desc_to_index["blue"])),
        ])
        cv2.imwrite(str(preview_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    return preview_path


def tile_feature_stack(config: dict[str, Any], stack_path: Path) -> list[TileRecord]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    image_dir = output_dir / "tiles" / "images" / "all"
    _reset_directory(image_dir, "*.png")

    tile_size = int(config["preprocessing"]["tile_size"])
    stride = int(config["preprocessing"]["stride"])
    nodata_threshold = float(config["preprocessing"].get("nodata_threshold", 0.4))
    normalize = bool(config["preprocessing"].get("normalize_to_uint8", True))
    normalization_sample_stride = max(1, int(config["preprocessing"].get("normalization_sample_stride", 1)))
    png_compression = int(config["preprocessing"].get("png_compression", 3))
    cloud_cfg = config["preprocessing"].get("cloud_mask", {})
    cloud_feature_name = cloud_cfg.get("feature_name", cloud_cfg.get("source_band_name", "scl"))
    cloud_excluded_values = [int(v) for v in cloud_cfg.get("exclude_values", [3, 8, 9, 10, 11])]
    max_cloud_fraction = cloud_cfg.get("max_fraction_per_tile")

    records: list[TileRecord] = []

    with rasterio.open(stack_path) as ds:
        height, width = ds.height, ds.width
        rows = _iter_offsets(height, tile_size, stride)
        cols = _iter_offsets(width, tile_size, stride)

        descriptions = {
            (ds.descriptions[i - 1] or f"band_{i}"): i
            for i in range(1, ds.count + 1)
        }
        render_channels = config["preprocessing"].get("render_channels")
        if render_channels:
            missing = [name for name in render_channels if name not in descriptions]
            if missing:
                raise ValueError(
                    f"Requested render_channels are missing from feature stack: {missing}. "
                    f"Available: {list(descriptions.keys())}"
                )
            read_indexes = [descriptions[name] for name in render_channels]
        else:
            read_indexes = list(range(1, min(ds.count, 3) + 1))
        feature_count = len(read_indexes)
        cloud_index = descriptions.get(cloud_feature_name) if max_cloud_fraction is not None else None
        # Use the original source bands to decide whether a tile is empty.
        # Otherwise different engineered render_channels can silently change how
        # many tiles survive preprocessing, which makes feature-set comparisons unfair.
        validity_indexes = [
            descriptions[name]
            for name in config["data"]["raster_band_map"].keys()
            if name in descriptions
        ]
        if not validity_indexes:
            validity_indexes = read_indexes

        for row_off in tqdm(rows, desc="tiling_rows"):
            for col_off in cols:
                win = Window(col_off=col_off, row_off=row_off, width=tile_size, height=tile_size)
                all_indexes = list(dict.fromkeys([
                    *read_indexes,
                    *validity_indexes,
                    *([cloud_index] if cloud_index is not None else []),
                ]))
                index_to_pos = {index: pos for pos, index in enumerate(all_indexes)}
                window_data = ds.read(all_indexes, window=win, boundless=True, fill_value=0)

                if cloud_index is not None:
                    cloud_chip = window_data[index_to_pos[cloud_index]]
                    cloud_stats = _cloud_stats_from_array(cloud_chip, cloud_excluded_values)
                    if cloud_stats["cloud_fraction"] > float(max_cloud_fraction):
                        continue

                chip = window_data[[index_to_pos[index] for index in read_indexes]]
                validity_chip = window_data[[index_to_pos[index] for index in validity_indexes]]
                zero_mask = np.all((~np.isfinite(validity_chip)) | np.isclose(validity_chip, 0), axis=0)
                if zero_mask.mean() > nodata_threshold:
                    continue

                chip = np.transpose(chip, (1, 2, 0))
                if feature_count == 1:
                    chip = np.repeat(chip, 3, axis=2)
                elif feature_count == 2:
                    chip = np.dstack([chip[:, :, 0], chip[:, :, 1], chip[:, :, 1]])

                if normalize:
                    chip = np.dstack([
                        _normalize_uint8(chip[:, :, i], sample_stride=normalization_sample_stride)
                        for i in range(3)
                    ])
                else:
                    chip = np.clip(chip, 0, 255).astype(np.uint8)

                tile_id = f"tile_r{row_off}_c{col_off}"
                out_path = image_dir / f"{tile_id}.png"
                cv2.imwrite(
                    str(out_path),
                    cv2.cvtColor(chip, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_PNG_COMPRESSION, png_compression],
                )

                bounds = rasterio.windows.bounds(win, ds.transform)
                records.append(
                    TileRecord(
                        tile_id=tile_id,
                        image_path=out_path,
                        bounds=bounds,
                        row_off=row_off,
                        col_off=col_off,
                        width=tile_size,
                        height=tile_size,
                    )
                )

    return records


def tile_feature_array(
    config: dict[str, Any],
    stack: np.ndarray,
    meta: dict[str, Any],
    feature_names: list[str],
) -> list[TileRecord]:
    output_dir = resolve_path(config, config["project"]["output_dir"])
    assert output_dir is not None
    image_dir = output_dir / "tiles" / "images" / "all"
    _reset_directory(image_dir, "*.png")

    tile_size = int(config["preprocessing"]["tile_size"])
    stride = int(config["preprocessing"]["stride"])
    nodata_threshold = float(config["preprocessing"].get("nodata_threshold", 0.4))
    normalize = bool(config["preprocessing"].get("normalize_to_uint8", True))
    normalization_sample_stride = max(1, int(config["preprocessing"].get("normalization_sample_stride", 1)))
    png_compression = int(config["preprocessing"].get("png_compression", 3))
    cloud_cfg = config["preprocessing"].get("cloud_mask", {})
    cloud_feature_name = cloud_cfg.get("feature_name", cloud_cfg.get("source_band_name", "scl"))
    cloud_excluded_values = [int(v) for v in cloud_cfg.get("exclude_values", [3, 8, 9, 10, 11])]
    max_cloud_fraction = cloud_cfg.get("max_fraction_per_tile")

    _, height, width = stack.shape
    rows = _iter_offsets(height, tile_size, stride)
    cols = _iter_offsets(width, tile_size, stride)
    transform = meta["transform"]

    descriptions = {name: i for i, name in enumerate(feature_names)}
    render_channels = config["preprocessing"].get("render_channels")
    if render_channels:
        missing = [name for name in render_channels if name not in descriptions]
        if missing:
            raise ValueError(
                f"Requested render_channels are missing from feature stack: {missing}. "
                f"Available: {list(descriptions.keys())}"
            )
        read_indexes = [descriptions[name] for name in render_channels]
    else:
        read_indexes = list(range(min(stack.shape[0], 3)))
    feature_count = len(read_indexes)
    cloud_index = descriptions.get(cloud_feature_name) if max_cloud_fraction is not None else None
    validity_indexes = [
        descriptions[name]
        for name in config["data"]["raster_band_map"].keys()
        if name in descriptions
    ]
    if not validity_indexes:
        validity_indexes = read_indexes

    records: list[TileRecord] = []
    for row_off in tqdm(rows, desc="tiling_rows"):
        for col_off in cols:
            all_indexes = list(dict.fromkeys([
                *read_indexes,
                *validity_indexes,
                *([cloud_index] if cloud_index is not None else []),
            ]))
            index_to_pos = {index: pos for pos, index in enumerate(all_indexes)}
            window_data = np.zeros((len(all_indexes), tile_size, tile_size), dtype=stack.dtype)
            row_end = min(row_off + tile_size, height)
            col_end = min(col_off + tile_size, width)
            window_data[:, : row_end - row_off, : col_end - col_off] = stack[
                all_indexes,
                row_off:row_end,
                col_off:col_end,
            ]

            if cloud_index is not None:
                cloud_chip = window_data[index_to_pos[cloud_index]]
                cloud_stats = _cloud_stats_from_array(cloud_chip, cloud_excluded_values)
                if cloud_stats["cloud_fraction"] > float(max_cloud_fraction):
                    continue

            chip = window_data[[index_to_pos[index] for index in read_indexes]]
            validity_chip = window_data[[index_to_pos[index] for index in validity_indexes]]
            zero_mask = np.all((~np.isfinite(validity_chip)) | np.isclose(validity_chip, 0), axis=0)
            if zero_mask.mean() > nodata_threshold:
                continue

            chip = np.transpose(chip, (1, 2, 0))
            if feature_count == 1:
                chip = np.repeat(chip, 3, axis=2)
            elif feature_count == 2:
                chip = np.dstack([chip[:, :, 0], chip[:, :, 1], chip[:, :, 1]])

            if normalize:
                chip = np.dstack([
                    _normalize_uint8(chip[:, :, i], sample_stride=normalization_sample_stride)
                    for i in range(3)
                ])
            else:
                chip = np.clip(chip, 0, 255).astype(np.uint8)

            tile_id = f"tile_r{row_off}_c{col_off}"
            out_path = image_dir / f"{tile_id}.png"
            cv2.imwrite(
                str(out_path),
                cv2.cvtColor(chip, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, png_compression],
            )

            win = Window(col_off=col_off, row_off=row_off, width=tile_size, height=tile_size)
            bounds = rasterio.windows.bounds(win, transform)
            records.append(
                TileRecord(
                    tile_id=tile_id,
                    image_path=out_path,
                    bounds=bounds,
                    row_off=row_off,
                    col_off=col_off,
                    width=tile_size,
                    height=tile_size,
                )
            )

    return records


def run_preprocess(config: dict[str, Any]) -> dict[str, Any]:
    stack, info = build_feature_stack(config)
    stack_path = save_feature_stack(config, stack, info["meta"], info["feature_names"])
    preview_path = export_rgb_preview(config, stack_path)
    cloud_cfg = config["preprocessing"].get("cloud_mask", {})
    cloud_summary = None
    if cloud_cfg:
        feature_name = cloud_cfg.get("feature_name", cloud_cfg.get("source_band_name", "scl"))
        excluded_values = [int(v) for v in cloud_cfg.get("exclude_values", [3, 8, 9, 10, 11])]
        if feature_name in info["feature_names"]:
            feature_idx = info["feature_names"].index(feature_name)
            cloud_summary = _cloud_stats_from_array(stack[feature_idx], excluded_values)
            max_scene_fraction = cloud_cfg.get("max_fraction_per_scene")
            if max_scene_fraction is not None and cloud_summary["cloud_fraction"] > float(max_scene_fraction):
                return {
                    "stack_path": str(stack_path),
                    "preview_path": str(preview_path) if preview_path else None,
                    "tile_count": 0,
                    "cloud_summary": cloud_summary,
                    "skipped_scene": True,
                }

    tiles = tile_feature_stack(config, stack_path)
    return {
        "stack_path": str(stack_path),
        "preview_path": str(preview_path) if preview_path else None,
        "tile_count": len(tiles),
        "cloud_summary": cloud_summary,
        "skipped_scene": False,
    }
