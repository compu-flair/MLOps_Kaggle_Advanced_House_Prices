#!/usr/bin/env python3
"""
Validate YAML config against a lightweight schema for the House Prices MLOps pipeline.

This script:
- Loads a YAML config via OmegaConf (so both defaults and Hydra-style overrides are supported)
- Applies reasonable default values for missing optional fields
- Validates the presence and types of required fields
- Writes a merged config with defaults applied to an output path (optional) and a default
  location under Outputs/house-prices-mlops/validated_config.yaml

Usage:
  python Outputs/house-prices-mlops/scripts/validate_config.py -c path/to/config.yaml [-o path/to/output.yaml]
"""

import argparse
import os
import sys
from typing import Any, Dict

from omegaconf import OmegaConf


def _apply_defaults(cfg: Dict[str, Any]) -> None:
    """
    Mutate cfg in place by applying sensible defaults for optional sections.
    """
    # data section
    data = cfg.setdefault("data", {})
    data.setdefault("train_csv", "")
    data.setdefault("test_csv", "")
    data.setdefault("target_col", "SalePrice")
    data.setdefault("features", [])

    # training section
    training = cfg.setdefault("training", {})
    training.setdefault("model_type", "XGBRegressor")
    training.setdefault("random_state", 42)
    training.setdefault("n_estimators", 500)
    training.setdefault("learning_rate", 0.05)
    training.setdefault("max_depth", 6)
    training.setdefault("subsample", 0.8)
    training.setdefault("colsample_bytree", 0.8)

    # evaluation section
    evaluation = cfg.setdefault("evaluation", {})
    evaluation.setdefault("cv_folds", 5)
    evaluation.setdefault("metric", "rmse")


def _validate_cfg(cfg: Dict[str, Any]) -> None:
    """
    Validate required fields and basic types. Raise ValueError on any validation failure.
    """
    # data
    if "data" not in cfg or not isinstance(cfg["data"], dict):
        raise ValueError("Missing required section: data")

    data = cfg["data"]
    if not isinstance(data.get("train_csv"), str) or not data["train_csv"]:
        raise ValueError("data.train_csv must be a non-empty string path to training data CSV.")

    if "test_csv" in data and not isinstance(data.get("test_csv"), str):
        raise ValueError("data.test_csv must be a string if provided.")

    if not isinstance(data.get("target_col"), str):
        raise ValueError("data.target_col must be a string.")

    if not isinstance(data.get("features"), list):
        raise ValueError("data.features must be a list of feature names (strings).")
    # ensure features are strings
    data["features"] = [str(f) for f in data["features"]]

    # training
    if "training" not in cfg or not isinstance(cfg["training"], dict):
        raise ValueError("Missing required section: training")

    training = cfg["training"]
    if "model_type" not in training or not isinstance(training["model_type"], str):
        raise ValueError("training.model_type must be a string.")
    for key in ("random_state", "n_estimators", "max_depth"):
        if key not in training:
            raise ValueError(f"training.{key} is required.")
        if not isinstance(training[key], int):
            raise ValueError(f"training.{key} must be an integer.")

    if "learning_rate" in training and not isinstance(training["learning_rate"], (float, int)):
        raise ValueError("training.learning_rate must be a number.")
    if "subsample" in training and not isinstance(training["subsample"], (float, int)):
        raise ValueError("training.subsample must be a number.")
    if "colsample_bytree" in training and not isinstance(training["colsample_bytree"], (float, int)):
        raise ValueError("training.colsample_bytree must be a number.")

    if training["n_estimators"] <= 0:
        raise ValueError("training.n_estimators must be > 0")
    if training["max_depth"] <= 0:
        raise ValueError("training.max_depth must be > 0")

    # evaluation
    if "evaluation" not in cfg or not isinstance(cfg["evaluation"], dict):
        raise ValueError("Missing required section: evaluation")

    evaluation = cfg["evaluation"]
    if "cv_folds" not in evaluation or not isinstance(evaluation["cv_folds"], int):
        raise ValueError("evaluation.cv_folds must be an integer.")
    if evaluation["cv_folds"] <= 0:
        raise ValueError("evaluation.cv_folds must be > 0")
    if "metric" not in evaluation or not isinstance(evaluation["metric"], str):
        raise ValueError("evaluation.metric must be a string.")


def _merge_and_validate(cfg_path: str) -> Dict[str, Any]:
    """
    Load YAML config, apply defaults, validate, and return the merged dict.
    """
    cfg = OmegaConf.load(cfg_path)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    # Apply defaults
    _apply_defaults(cfg_dict)

    # Validate
    _validate_cfg(cfg_dict)

    return cfg_dict


def _write_yaml(cfg: Dict[str, Any], out_path: str) -> None:
    """
    Write a YAML file from cfg dict preserving order where possible.
    """
    import yaml

    with open(out_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(
        description="Validate YAML config against schema for House Prices MLOps pipeline."
    )
    parser.add_argument("-c", "--config", required=True, help="Path to YAML config file.")
    parser.add_argument(
        "-o", "--out",
        default=None,
        help="Optional path to write merged config with defaults."
    )
    args = parser.parse_args()

    try:
        merged_cfg = _merge_and_validate(args.config)
    except Exception as e:
        print(f"Config validation failed: {e}", file=sys.stderr)
        sys.exit(2)

    print("Config is valid.")

    # Determine output path
    if args.out:
        out_path = args.out
    else:
        out_path = os.path.join("Outputs", "house-prices-mlops", "validated_config.yaml")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    _write_yaml(merged_cfg, out_path)
    print(f"Wrote merged config to: {out_path}")


if __name__ == "__main__":
    main()