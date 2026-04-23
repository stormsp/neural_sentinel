from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.crs import CRS


@dataclass
class Sentinel2BandSet:
    blue: Path
    green: Path
    red: Path
    nir: Path
    swir1: Path
    swir2: Path
    rededge1: Path | None = None
    nir_narrow: Path | None = None
    scl: Path | None = None
    tci: Path | None = None


def _infer_crs_from_tile_name(path: Path) -> CRS:
    name = path.name
    tile_token = None
    for part in name.split("_"):
        if part.startswith("T") and len(part) == 6:
            tile_token = part
            break

    if tile_token is None:
        raise ValueError(f"Could not infer Sentinel-2 tile from filename: {name}")

    zone = int(tile_token[1:3])
    lat_band = tile_token[3]
    northern = lat_band >= "N"
    proj4 = (
        f"+proj=utm +zone={zone} +datum=WGS84 +units=m +no_defs +type=crs"
        if northern
        else f"+proj=utm +zone={zone} +south +datum=WGS84 +units=m +no_defs +type=crs"
    )
    return CRS.from_string(proj4)


def _find_first(base: Path, pattern: str) -> Path:
    matches = sorted(base.rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"Could not find file matching pattern: {pattern}")
    return matches[0]


def discover_safe_bands(safe_dir: str | Path) -> Sentinel2BandSet:
    safe_path = Path(safe_dir)
    if not safe_path.exists():
        raise FileNotFoundError(f"SAFE directory not found: {safe_path}")

    return Sentinel2BandSet(
        blue=_find_first(safe_path, "*_B02_10m.jp2"),
        green=_find_first(safe_path, "*_B03_10m.jp2"),
        red=_find_first(safe_path, "*_B04_10m.jp2"),
        nir=_find_first(safe_path, "*_B08_10m.jp2"),
        swir1=_find_first(safe_path, "*_B11_20m.jp2"),
        swir2=_find_first(safe_path, "*_B12_20m.jp2"),
        rededge1=sorted(safe_path.rglob("*_B06_20m.jp2"))[0] if list(safe_path.rglob("*_B06_20m.jp2")) else None,
        nir_narrow=sorted(safe_path.rglob("*_B8A_20m.jp2"))[0] if list(safe_path.rglob("*_B8A_20m.jp2")) else None,
        scl=sorted(safe_path.rglob("*_SCL_20m.jp2"))[0] if list(safe_path.rglob("*_SCL_20m.jp2")) else None,
        tci=sorted(safe_path.rglob("*_TCI_10m.jp2"))[0] if list(safe_path.rglob("*_TCI_10m.jp2")) else None,
    )


def _read_resampled_to_match(src_path: Path, ref_dataset: rasterio.DatasetReader) -> np.ndarray:
    with rasterio.open(src_path) as src:
        data = src.read(
            1,
            out_shape=(ref_dataset.height, ref_dataset.width),
            resampling=Resampling.bilinear,
        ).astype(np.float32)
    return data


def _read_class_resampled_to_match(src_path: Path, ref_dataset: rasterio.DatasetReader) -> np.ndarray:
    with rasterio.open(src_path) as src:
        data = src.read(
            1,
            out_shape=(ref_dataset.height, ref_dataset.width),
            resampling=Resampling.nearest,
        ).astype(np.float32)
    return data


def export_safe_stack(safe_dir: str | Path, output_tif: str | Path) -> Path:
    bands = discover_safe_bands(safe_dir)
    output_path = Path(output_tif)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(bands.blue) as ref, \
        rasterio.open(bands.green) as green_src, \
        rasterio.open(bands.red) as red_src, \
        rasterio.open(bands.nir) as nir_src:
        stack = [
            ref.read(1).astype(np.float32),
            green_src.read(1).astype(np.float32),
            red_src.read(1).astype(np.float32),
            nir_src.read(1).astype(np.float32),
            _read_resampled_to_match(bands.swir1, ref),
            _read_resampled_to_match(bands.swir2, ref),
        ]
        descriptions = ["blue", "green", "red", "nir", "swir1", "swir2"]

        if bands.rededge1 is not None:
            stack.append(_read_resampled_to_match(bands.rededge1, ref))
            descriptions.append("rededge1")
        if bands.nir_narrow is not None:
            stack.append(_read_resampled_to_match(bands.nir_narrow, ref))
            descriptions.append("nir_narrow")
        if bands.scl is not None:
            stack.append(_read_class_resampled_to_match(bands.scl, ref))
            descriptions.append("scl")

        meta = ref.meta.copy()
        crs = ref.crs or _infer_crs_from_tile_name(bands.blue)
        meta.update(
            driver="GTiff",
            count=len(stack),
            dtype="float32",
            compress="deflate",
            predictor=2,
            crs=crs,
        )

        with rasterio.open(output_path, "w", **meta) as dst:
            for i, (arr, desc) in enumerate(zip(stack, descriptions, strict=True), start=1):
                dst.write(arr, i)
                dst.set_band_description(i, desc)

    return output_path
