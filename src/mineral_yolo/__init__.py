"""Utilities for building a mineral prospectivity YOLO pipeline."""

from __future__ import annotations

import os
from pathlib import Path


def _configure_proj_runtime() -> None:
    current = os.environ.get("PROJ_LIB")
    if current and "postgis" not in current.lower():
        return

    try:
        import rasterio
    except Exception:
        return

    proj_data = Path(rasterio.__file__).resolve().parent / "proj_data"
    if proj_data.exists():
        os.environ["PROJ_LIB"] = str(proj_data)
        os.environ.setdefault("PROJ_DATA", str(proj_data))


_configure_proj_runtime()
