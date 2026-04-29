from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = ROOT / "research_v5"
OUTPUT_ROOT = V5_ROOT / "outputs"
PAPER_TABLES = OUTPUT_ROOT / "paper_tables"
PAPER_FIGURES = OUTPUT_ROOT / "paper_figures"

V4_OUTPUT_ROOT = ROOT / "research_v4" / "outputs"
V3_OUTPUT_ROOT = ROOT / "research_v3" / "outputs"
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


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def clone_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(cfg)


def load_v4_benchmark() -> pd.DataFrame:
    return pd.read_csv(V4_OUTPUT_ROOT / "final_benchmark_by_dataset.csv")


def load_v4_defense_config(dataset: str) -> dict[str, Any]:
    return load_json(V4_OUTPUT_ROOT / "final_defense" / f"{dataset}_config_snapshot.json")


def load_v4_defense_benchmark() -> pd.DataFrame:
    return pd.read_csv(V4_OUTPUT_ROOT / "final_defense_benchmark.csv")


def load_v2_summary(dataset: str) -> dict[str, Any]:
    return load_json(ROOT / "outputs" / f"{dataset}_v2" / "summary.json")


def ordered(frame: pd.DataFrame, column: str = "dataset") -> pd.DataFrame:
    if column in frame.columns:
        frame = frame.copy()
        frame[column] = pd.Categorical(frame[column], categories=DATASET_ORDER, ordered=True)
        frame = frame.sort_values(column).reset_index(drop=True)
    return frame
