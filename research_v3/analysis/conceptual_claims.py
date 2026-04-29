from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import save_json


def attack_axes_comparison(v2_output_dirs: list[Path], out_dir: Path) -> pd.DataFrame:
    rows = []
    for out in v2_output_dirs:
        summary = json.loads((out / "summary.json").read_text())
        transfer = pd.read_csv(out / "transferability.csv")
        metrics = pd.read_csv(out / "metrics.csv")
        attack_frame = metrics[metrics["attack"] != "clean"]
        grouped = attack_frame.groupby("attack").agg(
            effectiveness=("attack_success_rate", "mean"),
            realism=("attack_realism_score", "mean"),
            cost=("evasion_cost", "mean"),
        ).reset_index()
        transfer_group = transfer.groupby("attack").agg(transferability=("transfer_attack_success_rate", "mean")).reset_index()
        merged = grouped.merge(transfer_group, on="attack", how="left")
        merged["dataset"] = summary["experiment_name"]
        rows.extend(merged.to_dict(orient="records"))
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "attack_axes_comparison.csv", index=False)
    _plot_attack_tradeoff(frame, out_dir / "attack_tradeoff_scatter.png")
    return frame


def exploitability_analysis(v2_output_dirs: list[Path], out_dir: Path) -> pd.DataFrame:
    rows = []
    for out in v2_output_dirs:
        metrics = pd.read_csv(out / "metrics.csv")
        attack_frame = metrics[metrics["attack"] != "clean"].copy()
        for model, group in attack_frame.groupby("model"):
            sensitivity = group["attack_success_rate"].to_numpy(dtype=float)
            perturb = group["perturbation_magnitude"].to_numpy(dtype=float)
            rows.append(
                {
                    "dataset": out.name,
                    "model": model,
                    "local_lipschitz_proxy": float(np.mean(np.abs(group["delta_auc"]) / (group["perturbation_magnitude"] + 1e-6))),
                    "score_variance_under_perturbation": float(np.var(group["attack_recall"])),
                    "sensitivity_entropy": float(-(np.clip(sensitivity, 1e-9, 1.0) * np.log(np.clip(sensitivity, 1e-9, 1.0))).sum()),
                    "adversarial_gain_normalized": float(np.mean(group["attack_success_rate"] / (group["recall"] + 1e-6))),
                    "mean_perturbation": float(np.mean(perturb)),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "model_exploitability_analysis.csv", index=False)
    _plot_exploitability(frame, out_dir / "simple_vs_deep_exploitability.png")
    return frame


def feature_concentration_analysis(v2_output_dirs: list[Path], out_dir: Path) -> pd.DataFrame:
    rows = []
    for out in v2_output_dirs:
        feat = pd.read_csv(out / "feature_sensitivity.csv")
        metrics = pd.read_csv(out / "metrics.csv")
        attack_frame = metrics[metrics["attack"] != "clean"]
        for (model, attack), group in feat.groupby(["model", "attack"]):
            weights = group["mean_abs_delta"].to_numpy(dtype=float)
            weights = weights / (weights.sum() + 1e-9)
            entropy = float(-(weights * np.log(weights + 1e-9)).sum())
            concentration = float(weights.max())
            metric_row = attack_frame[(attack_frame["model"] == model) & (attack_frame["attack"] == attack)].head(1)
            if metric_row.empty:
                continue
            rows.append(
                {
                    "dataset": out.name,
                    "model": model,
                    "attack": attack,
                    "importance_entropy": entropy,
                    "feature_concentration": concentration,
                    "attack_success_rate": float(metric_row.iloc[0]["attack_success_rate"]),
                    "transferability_proxy": float(metric_row.iloc[0].get("attack_realism_score", 0.0)),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "feature_concentration_analysis.csv", index=False)
    _plot_concentration(frame, out_dir / "importance_entropy_vs_attack_success.png")
    return frame


def _plot_attack_tradeoff(frame: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.scatter(frame["realism"], frame["effectiveness"], c=frame["transferability"], s=100, cmap="viridis")
    for _, row in frame.iterrows():
        plt.annotate(f"{row['dataset']}:{row['attack']}", (row["realism"], row["effectiveness"]), fontsize=7)
    plt.xlabel("Realism")
    plt.ylabel("Effectiveness")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_exploitability(frame: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.scatter(frame["local_lipschitz_proxy"], frame["adversarial_gain_normalized"], s=100)
    for _, row in frame.iterrows():
        plt.annotate(f"{row['dataset']}:{row['model']}", (row["local_lipschitz_proxy"], row["adversarial_gain_normalized"]), fontsize=7)
    plt.xlabel("Local Lipschitz proxy")
    plt.ylabel("Adversarial gain normalized")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_concentration(frame: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.scatter(frame["importance_entropy"], frame["attack_success_rate"], s=90)
    plt.xlabel("Importance entropy")
    plt.ylabel("Attack success rate")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
