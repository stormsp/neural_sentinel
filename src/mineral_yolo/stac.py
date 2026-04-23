from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds


EARTH_SEARCH_API = "https://earth-search.aws.element84.com/v1"


@dataclass
class StacBandSet:
    blue: str
    green: str
    red: str
    nir: str
    swir1: str
    swir2: str
    rededge1: str | None = None
    nir_narrow: str | None = None
    scl: str | None = None
    visual: str | None = None


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def _get_json(url: str) -> dict[str, Any]:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.json()


def _normalize_rfc3339_date(value: str, end: bool = False) -> str:
    if "T" in value:
        return value
    suffix = "23:59:59Z" if end else "00:00:00Z"
    return f"{value}T{suffix}"


def search_sentinel2_items(
    bbox: list[float],
    date_start: str,
    date_end: str,
    limit: int = 20,
    collection: str = "sentinel-2-l2a",
    cloud_max: float | None = None,
) -> list[dict[str, Any]]:
    payload = {
        "collections": [collection],
        "bbox": bbox,
        "datetime": f"{_normalize_rfc3339_date(date_start)}/{_normalize_rfc3339_date(date_end, end=True)}",
        "limit": limit,
    }
    data = _post_json(f"{EARTH_SEARCH_API}/search", payload)
    features = data.get("features", [])

    if cloud_max is not None:
        features = [
            feat
            for feat in features
            if float(feat.get("properties", {}).get("eo:cloud_cover", 1000.0)) <= cloud_max
        ]

    features.sort(key=lambda feat: float(feat.get("properties", {}).get("eo:cloud_cover", 1000.0)))
    return features


def get_stac_item(item_id: str, collection: str = "sentinel-2-l2a") -> dict[str, Any]:
    return _get_json(f"{EARTH_SEARCH_API}/collections/{collection}/items/{item_id}")


def summarize_stac_item(item: dict[str, Any]) -> dict[str, Any]:
    properties = item.get("properties", {})
    return {
        "id": item.get("id"),
        "datetime": properties.get("datetime"),
        "cloud_cover": properties.get("eo:cloud_cover"),
        "grid_code": properties.get("grid:code"),
        "epsg": properties.get("proj:epsg"),
        "bbox": item.get("bbox"),
    }


def _find_asset_href(item: dict[str, Any], key: str) -> str | None:
    asset = item.get("assets", {}).get(key)
    if not asset:
        return None
    return asset.get("href")


def discover_stac_bands(item: dict[str, Any]) -> StacBandSet:
    required = {
        "blue": _find_asset_href(item, "blue"),
        "green": _find_asset_href(item, "green"),
        "red": _find_asset_href(item, "red"),
        "nir": _find_asset_href(item, "nir"),
        "swir1": _find_asset_href(item, "swir16"),
        "swir2": _find_asset_href(item, "swir22"),
    }
    missing = [name for name, href in required.items() if href is None]
    if missing:
        raise ValueError(f"STAC item is missing required assets: {missing}")

    return StacBandSet(
        blue=required["blue"],
        green=required["green"],
        red=required["red"],
        nir=required["nir"],
        swir1=required["swir1"],
        swir2=required["swir2"],
        rededge1=_find_asset_href(item, "rededge1"),
        nir_narrow=_find_asset_href(item, "nir08"),
        scl=_find_asset_href(item, "scl"),
        visual=_find_asset_href(item, "visual"),
    )


def _read_resampled_to_match(src_path: str, ref_dataset: rasterio.DatasetReader) -> np.ndarray:
    with rasterio.open(src_path) as src:
        data = src.read(
            1,
            out_shape=(ref_dataset.height, ref_dataset.width),
            resampling=Resampling.bilinear,
        ).astype(np.float32)
    return data


def _read_window(
    src_path: str,
    bounds: tuple[float, float, float, float] | None = None,
    out_shape: tuple[int, int] | None = None,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    with rasterio.open(src_path) as src:
        kwargs: dict[str, Any] = {}
        if bounds is not None:
            window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
            window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            kwargs["window"] = window
        if out_shape is not None:
            kwargs["out_shape"] = out_shape
            kwargs["resampling"] = resampling
        return src.read(1, **kwargs).astype(np.float32)


def export_stac_item_stack(
    item_id: str,
    output_tif: str | Path,
    collection: str = "sentinel-2-l2a",
    clip_bbox_wgs84: list[float] | None = None,
) -> Path:
    item = get_stac_item(item_id=item_id, collection=collection)
    bands = discover_stac_bands(item)
    output_path = Path(output_tif)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(bands.blue) as ref:
        read_window = None
        meta = ref.meta.copy()
        read_bounds = None
        if clip_bbox_wgs84 is not None:
            clip_bounds = transform_bounds(
                "EPSG:4326",
                ref.crs,
                *clip_bbox_wgs84,
                densify_pts=21,
            )
            read_window = from_bounds(*clip_bounds, transform=ref.transform).round_offsets().round_lengths()
            read_window = read_window.intersection(rasterio.windows.Window(0, 0, ref.width, ref.height))
            read_bounds = rasterio.windows.bounds(read_window, ref.transform)
            meta.update(
                width=int(read_window.width),
                height=int(read_window.height),
                transform=rasterio.windows.transform(read_window, ref.transform),
            )

        blue = ref.read(1, window=read_window).astype(np.float32)
        target_shape = blue.shape
        stack = [
            blue,
            _read_window(bands.green, read_bounds),
            _read_window(bands.red, read_bounds),
            _read_window(bands.nir, read_bounds),
            _read_window(bands.swir1, read_bounds, out_shape=target_shape),
            _read_window(bands.swir2, read_bounds, out_shape=target_shape),
        ]
        descriptions = ["blue", "green", "red", "nir", "swir1", "swir2"]

        if bands.rededge1 is not None:
            stack.append(_read_window(bands.rededge1, read_bounds, out_shape=target_shape))
            descriptions.append("rededge1")
        if bands.nir_narrow is not None:
            stack.append(_read_window(bands.nir_narrow, read_bounds, out_shape=target_shape))
            descriptions.append("nir_narrow")
        if bands.scl is not None:
            stack.append(
                _read_window(
                    bands.scl,
                    read_bounds,
                    out_shape=target_shape,
                    resampling=Resampling.nearest,
                )
            )
            descriptions.append("scl")

        meta.update(
            driver="GTiff",
            count=len(stack),
            dtype="float32",
            compress="deflate",
            predictor=2,
        )

        with rasterio.open(output_path, "w", **meta) as dst:
            for i, (arr, desc) in enumerate(zip(stack, descriptions, strict=True), start=1):
                dst.write(arr, i)
                dst.set_band_description(i, desc)

    return output_path
