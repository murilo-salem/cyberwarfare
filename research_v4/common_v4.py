from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
V4_ROOT = ROOT / "research_v4"
OUTPUT_ROOT = V4_ROOT / "outputs"
PAPER_TABLES = OUTPUT_ROOT / "paper_tables"
PAPER_FIGURES = OUTPUT_ROOT / "paper_figures"
APPENDIX_TABLES = OUTPUT_ROOT / "appendix_tables"

V3_OUTPUT_ROOT = ROOT / "research_v3" / "outputs"
V2_OUTPUT_ROOT = ROOT / "outputs"

SEEDS = [11, 17, 23, 29, 41]
DATASET_ORDER = ["cicids2017", "cicids2018", "unsw_nb15", "ton_iot", "nab"]
DATASET_CONFIGS = {
    "cicids2017": ROOT / "configs" / "cicids2017_v2.yaml",
    "cicids2018": ROOT / "configs" / "cicids2018_v2.yaml",
    "unsw_nb15": ROOT / "configs" / "unsw_nb15_v2.yaml",
    "ton_iot": ROOT / "configs" / "ton_iot_v2.yaml",
    "nab": ROOT / "configs" / "nab_v2.yaml",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def save_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clone_config(config: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(config)


def load_multi_seed_metrics() -> pd.DataFrame:
    return pd.read_csv(V3_OUTPUT_ROOT / "stats_suite" / "multi_seed_metrics.csv")


def load_metrics_with_ci() -> pd.DataFrame:
    return pd.read_csv(V3_OUTPUT_ROOT / "stats_suite" / "metrics_with_ci.csv")


def load_pvalues() -> pd.DataFrame:
    path = V3_OUTPUT_ROOT / "stats_suite" / "pvalues_table.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_ablation_adv_training() -> pd.DataFrame:
    return pd.read_csv(V3_OUTPUT_ROOT / "ablation_suite" / "ablation_adv_training.csv")


def load_feature_hardening() -> pd.DataFrame:
    return pd.read_csv(V3_OUTPUT_ROOT / "ablation_suite" / "feature_hardening_ablation.csv")


def load_defensive_v21_comparison() -> pd.DataFrame:
    return pd.read_csv(V3_OUTPUT_ROOT / "defensive_v21" / "defensive_v21_comparison.csv")


def dataset_output_dir(dataset: str) -> Path:
    return V2_OUTPUT_ROOT / f"{dataset}_v2"


def load_v2_summary(dataset: str) -> dict[str, Any]:
    return load_json(dataset_output_dir(dataset) / "summary.json")


def load_v2_metrics(dataset: str) -> pd.DataFrame:
    return pd.read_csv(dataset_output_dir(dataset) / "metrics.csv")


def load_v2_transferability(dataset: str) -> pd.DataFrame:
    return pd.read_csv(dataset_output_dir(dataset) / "transferability.csv")


def load_v2_feature_sensitivity(dataset: str) -> pd.DataFrame:
    return pd.read_csv(dataset_output_dir(dataset) / "feature_sensitivity.csv")


def normalize_dataset_name(name: str) -> str:
    name = str(name)
    for dataset in DATASET_ORDER:
        if dataset in name:
            return dataset
    return name


def order_dataset_frame(frame: pd.DataFrame, column: str = "dataset") -> pd.DataFrame:
    if column in frame.columns:
        frame = frame.copy()
        frame[column] = pd.Categorical(frame[column], categories=DATASET_ORDER, ordered=True)
        frame = frame.sort_values(column).reset_index(drop=True)
    return frame
