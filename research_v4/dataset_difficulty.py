from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common_v4 import DATASET_ORDER, OUTPUT_ROOT, ensure_dir, load_multi_seed_metrics


def compute_dataset_difficulty(multi_seed: pd.DataFrame | None = None, out_dir: Path | None = None) -> pd.DataFrame:
    multi_seed = multi_seed if multi_seed is not None else load_multi_seed_metrics()
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(out_dir)

    clean = multi_seed[multi_seed["attack"] == "clean"].copy()
    attack = multi_seed[multi_seed["attack"] != "clean"].copy()

    clean_summary = (
        clean.groupby("dataset", as_index=False)
        .agg(
            clean_recall_mean=("recall", "mean"),
            clean_auc_mean=("auc", "mean"),
            clean_recall_std=("recall", "std"),
        )
    )
    attack_summary = (
        attack.groupby("dataset", as_index=False)
        .agg(
            mean_attack_recall=("attack_recall", "mean"),
            mean_robustness_gap=("robustness_gap", "mean"),
            mean_attack_success_rate=("attack_success_rate", "mean"),
            mean_evasion_cost=("evasion_cost", "mean"),
            mean_realism=("attack_realism_score", "mean"),
        )
    )
    frame = clean_summary.merge(attack_summary, on="dataset", how="left")
    frame["dataset_difficulty_index"] = 0.6 * (1.0 - frame["clean_recall_mean"]) + 0.4 * (1.0 - frame["clean_auc_mean"])
    frame["adversarial_vulnerability_index"] = 0.5 * frame["mean_robustness_gap"].clip(lower=0.0) + 0.5 * frame["mean_attack_success_rate"].clip(lower=0.0)
    frame["fragility_adjusted_by_difficulty"] = frame["adversarial_vulnerability_index"] / (frame["dataset_difficulty_index"] + 1e-6)
    frame["cost_adjusted_fragility"] = frame["adversarial_vulnerability_index"] / (frame["mean_evasion_cost"] + 1e-6)
    frame["difficulty_label"] = np.where(frame["dataset_difficulty_index"] >= frame["dataset_difficulty_index"].median(), "hard", "easier")
    frame["fragility_label"] = np.where(frame["fragility_adjusted_by_difficulty"] >= frame["fragility_adjusted_by_difficulty"].median(), "fragile", "stable")
    frame["diagnosis"] = frame["difficulty_label"] + "_" + frame["fragility_label"]
    frame["dataset"] = pd.Categorical(frame["dataset"], categories=DATASET_ORDER, ordered=True)
    frame = frame.sort_values("dataset").reset_index(drop=True)
    frame.to_csv(out_dir / "dataset_difficulty_analysis.csv", index=False)
    return frame
