from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = ROOT / "research_v3"
OUTPUT_ROOT = V3_ROOT / "outputs"
CACHE_ROOT = V3_ROOT / "cache"


@dataclass
class ExperimentSpec:
    dataset: str
    config_path: str
    seed: int
    training_regime: str
    evaluation_protocol: str
    model_variant: str
    attack_variant: str
    budget: str
    feature_hardening: str


SEEDS = [11, 17, 23, 29, 41]
DATASET_CONFIGS = {
    "cicids2017": "configs/cicids2017_v2.yaml",
    "cicids2018": "configs/cicids2018_v2.yaml",
    "unsw_nb15": "configs/unsw_nb15_v2.yaml",
    "ton_iot": "configs/ton_iot_v2.yaml",
    "nab": "configs/nab_v2.yaml",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)


def clone_config(config: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(config)


def principal_model_subset(config: dict[str, Any]) -> dict[str, Any]:
    cfg = clone_config(config)
    allowed = {"isolation_forest", "autoencoder", "transformer_encoder"}
    cfg["models"] = [model for model in cfg["models"] if model["name"] in allowed]
    cfg["attacks"] = [attack for attack in cfg["attacks"] if attack["name"] in {"fgsm", "pgd", "mimicry", "black_box", "noise_injection"}]
    if "analysis" in cfg:
        cfg["analysis"]["transferability_attacks"] = ["pgd", "mimicry", "black_box"]
    return cfg


def ablation_model_subset(config: dict[str, Any]) -> dict[str, Any]:
    cfg = clone_config(config)
    allowed = {"isolation_forest", "transformer_encoder"}
    cfg["models"] = [model for model in cfg["models"] if model["name"] in allowed]
    cfg["attacks"] = [attack for attack in cfg["attacks"] if attack["name"] in {"fgsm", "pgd", "mimicry", "black_box", "noise_injection"}]
    return cfg


def set_seed_in_config(config: dict[str, Any], seed: int, experiment_name: str, output_dir: str | Path) -> dict[str, Any]:
    cfg = clone_config(config)
    cfg["seed"] = seed
    cfg["experiment_name"] = experiment_name
    cfg["output_dir"] = str(output_dir)
    return cfg


def load_summary(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = []
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (0.0, 0.0)
    for _ in range(n_boot):
        draw = rng.choice(values, size=len(values), replace=True)
        samples.append(float(np.mean(draw)))
    low = float(np.quantile(samples, alpha / 2))
    high = float(np.quantile(samples, 1 - alpha / 2))
    return low, high
