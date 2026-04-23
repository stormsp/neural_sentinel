from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


VARIANTS = {
    "dpca": {
        "suffix": "lit_dpca",
        "render_channels": ["pca_dpca_1", "pca_dpca_2", "oh_b11_b12"],
        "indices": [
            {"name": "feo_b4_b2", "formula": "red / (blue + 1e-6)"},
            {"name": "oh_b11_b12", "formula": "swir1 / (swir2 + 1e-6)"},
            {"name": "ndvi", "formula": "(nir - red) / (nir + red + 1e-6)"},
        ],
        "pca_feature_sets": [
            {
                "name": "sentinel_review_set1",
                "prefix": "pca_s1",
                "bands": ["green", "rededge1", "nir_narrow", "swir1"],
                "n_components": 3,
            },
            {
                "name": "sentinel_review_set2",
                "prefix": "pca_s2",
                "bands": ["green", "nir", "swir1", "swir2"],
                "n_components": 3,
            },
            {
                "name": "sentinel_dpca_set",
                "prefix": "pca_dpca",
                "bands": ["blue", "nir_narrow", "swir1", "swir2"],
                "n_components": 3,
            },
        ],
    },
    "vegetation": {
        "suffix": "lit_veg",
        "render_channels": ["feo_b4_b2", "oh_b11_b12", "ndvi"],
        "indices": [
            {"name": "feo_b4_b2", "formula": "red / (blue + 1e-6)"},
            {"name": "oh_b11_b12", "formula": "swir1 / (swir2 + 1e-6)"},
            {"name": "ndvi", "formula": "(nir - red) / (nir + red + 1e-6)"},
        ],
        "pca_feature_sets": [
            {
                "name": "sentinel_review_set1",
                "prefix": "pca_s1",
                "bands": ["green", "rededge1", "nir_narrow", "swir1"],
                "n_components": 3,
            },
            {
                "name": "sentinel_review_set2",
                "prefix": "pca_s2",
                "bands": ["green", "nir", "swir1", "swir2"],
                "n_components": 3,
            },
        ],
    },
}


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _save_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)


def generate_variant(
    base_config_path: Path,
    merge_summary_path: Path,
    variant_name: str,
    output_training_model: str,
    epochs: int,
    patience: int,
) -> dict:
    if variant_name not in VARIANTS:
        raise KeyError(f"Unknown variant: {variant_name}")

    variant = VARIANTS[variant_name]
    base_config = _load_yaml(base_config_path)
    merge_summary = json.loads(merge_summary_path.read_text(encoding="utf-8"))
    config_paths = [Path(item["config"]) for item in merge_summary["scenes"]]
    generated_scene_configs: list[str] = []

    for scene_config_path in config_paths:
        scene_cfg = _load_yaml(scene_config_path)
        original_name = scene_cfg["project"]["name"]
        new_name = f"{original_name}_{variant['suffix']}"
        scene_cfg["project"]["name"] = new_name
        scene_cfg["project"]["output_dir"] = f"../outputs/{new_name}"
        scene_cfg.setdefault("preprocessing", {})["render_channels"] = list(variant["render_channels"])
        scene_cfg["preprocessing"]["indices"] = list(variant["indices"])
        scene_cfg["preprocessing"]["pca_feature_sets"] = list(variant["pca_feature_sets"])

        new_config_path = scene_config_path.with_name(f"{scene_config_path.stem}_{variant['suffix']}.yaml")
        _save_yaml(new_config_path, scene_cfg)
        generated_scene_configs.append(str(new_config_path))

    merged_cfg = _load_yaml(base_config_path)
    merged_name = f"{merged_cfg['project']['name']}_{variant['suffix']}"
    merged_cfg["project"]["name"] = merged_name
    merged_cfg["project"]["output_dir"] = f"../outputs/{merged_name}"
    merged_cfg.setdefault("preprocessing", {})["render_channels"] = list(variant["render_channels"])
    merged_cfg["preprocessing"]["indices"] = list(variant["indices"])
    merged_cfg["preprocessing"]["pca_feature_sets"] = list(variant["pca_feature_sets"])
    merged_cfg.setdefault("training", {})["model"] = output_training_model
    merged_cfg["training"]["epochs"] = epochs
    merged_cfg["training"]["patience"] = patience

    merged_config_path = base_config_path.with_name(f"{base_config_path.stem}_{variant['suffix']}.yaml")
    _save_yaml(merged_config_path, merged_cfg)

    summary = {
        "variant": variant_name,
        "scene_configs": generated_scene_configs,
        "merged_config": str(merged_config_path),
    }
    summary_path = merge_summary_path.with_name(f"{base_config_path.stem}_{variant['suffix']}_config_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--merge-summary", required=True)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--training-model", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    summary = generate_variant(
        base_config_path=Path(args.base_config),
        merge_summary_path=Path(args.merge_summary),
        variant_name=args.variant,
        output_training_model=args.training_model,
        epochs=args.epochs,
        patience=args.patience,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
