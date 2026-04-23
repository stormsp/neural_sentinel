from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping.")

    cfg["_config_path"] = str(config_path.resolve())
    cfg["_config_dir"] = str(config_path.resolve().parent)
    return cfg


def resolve_path(config: dict[str, Any], value: str | None) -> Path | None:
    if value is None:
        return None

    path = Path(value)
    if path.is_absolute():
        return path

    return Path(config["_config_dir"]) / path
