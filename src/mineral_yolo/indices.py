from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class ComputedFeature:
    name: str
    array: np.ndarray


def safe_formula_eval(formula: str, variables: dict[str, np.ndarray]) -> np.ndarray:
    allowed_globals = {
        "__builtins__": {},
        "np": np,
        "abs": np.abs,
        "sqrt": np.sqrt,
        "log": np.log,
        "log1p": np.log1p,
        "exp": np.exp,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "clip": np.clip,
        "where": np.where,
        "power": np.power,
        "minimum": np.minimum,
        "maximum": np.maximum,
        "mean": np.mean,
    }
    return eval(formula, allowed_globals, variables)


def compute_indices(
    named_bands: dict[str, np.ndarray],
    index_specs: Iterable[dict],
) -> list[ComputedFeature]:
    features: list[ComputedFeature] = []
    for spec in index_specs:
        name = spec["name"]
        formula = spec["formula"]
        result = safe_formula_eval(formula, named_bands).astype(np.float32)
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        features.append(ComputedFeature(name=name, array=result))
    return features


def compute_auto_engineered_features(
    named_bands: dict[str, np.ndarray],
    auto_cfg: dict[str, Any] | None,
) -> list[ComputedFeature]:
    if not auto_cfg or not auto_cfg.get("enabled", False):
        return []

    band_names = list(auto_cfg.get("bands") or [])
    if not band_names:
        band_names = [name for name in named_bands.keys() if name != "scl"]

    missing = [name for name in band_names if name not in named_bands]
    if missing:
        raise ValueError(
            f"auto_features references missing bands: {missing}. "
            f"Available: {list(named_bands.keys())}"
        )

    eps = float(auto_cfg.get("epsilon", 1.0e-6))
    pairwise_ops = set(auto_cfg.get("pairwise_ops") or [])
    unary_ops = set(auto_cfg.get("unary_ops") or [])

    features: list[ComputedFeature] = []
    for left_name, right_name in combinations(band_names, 2):
        left = named_bands[left_name]
        right = named_bands[right_name]

        if "sum" in pairwise_ops:
            features.append(
                ComputedFeature(f"{left_name}_plus_{right_name}", (left + right).astype(np.float32))
            )
        if "difference" in pairwise_ops:
            features.append(
                ComputedFeature(f"{left_name}_minus_{right_name}", (left - right).astype(np.float32))
            )
            features.append(
                ComputedFeature(f"{right_name}_minus_{left_name}", (right - left).astype(np.float32))
            )
        if "product" in pairwise_ops:
            features.append(
                ComputedFeature(f"{left_name}_mul_{right_name}", (left * right).astype(np.float32))
            )
        if "ratio" in pairwise_ops:
            features.append(
                ComputedFeature(f"{left_name}_div_{right_name}", (left / (right + eps)).astype(np.float32))
            )
            features.append(
                ComputedFeature(f"{right_name}_div_{left_name}", (right / (left + eps)).astype(np.float32))
            )
        if "normalized_difference" in pairwise_ops:
            nd = (left - right) / (left + right + eps)
            features.append(
                ComputedFeature(f"{left_name}_nd_{right_name}", nd.astype(np.float32))
            )

    for band_name in band_names:
        band = named_bands[band_name]
        if "square" in unary_ops:
            features.append(ComputedFeature(f"{band_name}_square", np.square(band).astype(np.float32)))
        if "sqrt_abs" in unary_ops:
            features.append(
                ComputedFeature(f"{band_name}_sqrt_abs", np.sqrt(np.abs(band)).astype(np.float32))
            )
        if "log1p_abs" in unary_ops:
            features.append(
                ComputedFeature(f"{band_name}_log1p_abs", np.log1p(np.abs(band)).astype(np.float32))
            )

    normalized: list[ComputedFeature] = []
    for feature in features:
        arr = np.nan_to_num(feature.array, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        normalized.append(ComputedFeature(name=feature.name, array=arr))
    return normalized


def compute_pca_features(
    stack: np.ndarray,
    n_components: int,
    valid_mask: np.ndarray | None = None,
    prefix: str = "pca",
) -> list[ComputedFeature]:
    bands, height, width = stack.shape
    flat = stack.reshape(bands, height * width).T

    if valid_mask is None:
        valid_mask = np.ones(height * width, dtype=bool)
    else:
        valid_mask = valid_mask.reshape(height * width)

    valid_pixels = flat[valid_mask]
    if len(valid_pixels) == 0:
        raise ValueError("No valid pixels available for PCA.")

    pca = PCA(n_components=n_components, random_state=0)
    transformed = pca.fit_transform(valid_pixels)

    out = np.zeros((height * width, n_components), dtype=np.float32)
    out[valid_mask] = transformed.astype(np.float32)
    out = out.reshape(height, width, n_components)

    return [
        ComputedFeature(name=f"{prefix}_{idx + 1}", array=out[:, :, idx])
        for idx in range(n_components)
    ]


def compute_pca_feature_sets(
    named_bands: dict[str, np.ndarray],
    pca_specs: Iterable[dict],
) -> list[ComputedFeature]:
    features: list[ComputedFeature] = []
    for spec in pca_specs:
        band_names = spec.get("bands") or []
        missing = [name for name in band_names if name not in named_bands]
        if missing:
            raise ValueError(
                f"PCA feature set references missing bands: {missing}. "
                f"Available: {list(named_bands.keys())}"
            )

        stack = np.stack([named_bands[name] for name in band_names], axis=0).astype(np.float32)
        valid_mask = np.all(np.isfinite(stack), axis=0)
        n_components = int(spec.get("n_components", min(3, len(band_names))))
        prefix = str(spec.get("prefix", spec.get("name", "pca_set")))
        features.extend(
            compute_pca_features(
                stack,
                n_components=n_components,
                valid_mask=valid_mask,
                prefix=prefix,
            )
        )
    return features
