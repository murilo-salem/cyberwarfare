from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common import save_json


def summarize_adv_training(frame: pd.DataFrame, out_dir: Path) -> None:
    frame.to_csv(out_dir / "ablation_adv_training.csv", index=False)
    summary = (
        frame.groupby(["dataset", "model", "training_regime"])
        .agg(
            clean_recall=("clean_recall", "mean"),
            attack_recall=("attack_recall", "mean"),
            robustness_gap=("robustness_gap", "mean"),
            attack_success_rate=("attack_success_rate", "mean"),
            clean_auc=("clean_auc", "mean"),
            attack_auc=("attack_auc", "mean"),
            false_positive_rate=("false_positive_rate", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    save_json(out_dir / "ablation_adv_training_summary.json", summary)
    _plot_adv_training(frame, out_dir / "ablation_adv_training_plot.png")


def summarize_architecture(frame: pd.DataFrame, out_dir: Path) -> None:
    frame.to_csv(out_dir / "ablation_architecture.csv", index=False)
    _plot_architecture(frame, out_dir / "architecture_vs_training_effect.png")


def summarize_budget(frame: pd.DataFrame, out_dir: Path) -> None:
    frame.to_csv(out_dir / "attack_budget_sweep.csv", index=False)
    _plot_budget(frame, out_dir / "pgd_budget_vs_robustness.png")


def summarize_feature_hardening(frame: pd.DataFrame, out_dir: Path) -> None:
    frame.to_csv(out_dir / "feature_hardening_ablation.csv", index=False)
    _plot_feature_hardening(frame, out_dir / "feature_drop_impact.png")


def summarize_realism_sensitivity(frame: pd.DataFrame, out_dir: Path) -> None:
    frame.to_csv(out_dir / "realism_score_sensitivity.csv", index=False)
    _plot_realism(frame, out_dir / "realism_score_rank_stability.png")


def _plot_adv_training(frame: pd.DataFrame, out_path: Path) -> None:
    subset = frame.groupby("training_regime").agg(robustness_gap=("robustness_gap", "mean"), clean_recall=("clean_recall", "mean")).reset_index()
    plt.figure(figsize=(8, 5))
    plt.scatter(subset["clean_recall"], subset["robustness_gap"], s=90)
    for _, row in subset.iterrows():
        plt.annotate(row["training_regime"], (row["clean_recall"], row["robustness_gap"]))
    plt.xlabel("Clean recall")
    plt.ylabel("Robustness gap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_architecture(frame: pd.DataFrame, out_path: Path) -> None:
    regime_col = "training_regime" if "training_regime" in frame.columns else "training_variant"
    subset = frame.groupby(["architecture", regime_col]).agg(attack_recall=("attack_recall", "mean")).reset_index()
    pivot = subset.pivot(index="architecture", columns=regime_col, values="attack_recall").fillna(0.0)
    pivot.plot(kind="bar", figsize=(10, 5))
    plt.ylabel("Attack recall")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_budget(frame: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    for dataset, ds_frame in frame.groupby("dataset"):
        ordered = ds_frame.sort_values("epsilon")
        plt.plot(ordered["epsilon"], ordered["robustness_gap"], marker="o", label=dataset)
    plt.xlabel("PGD epsilon")
    plt.ylabel("Robustness gap")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_feature_hardening(frame: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    subset = frame.groupby(["dataset", "hardening"]).agg(attack_success_rate=("attack_success_rate", "mean")).reset_index()
    for dataset, ds_frame in subset.groupby("dataset"):
        plt.plot(ds_frame["hardening"], ds_frame["attack_success_rate"], marker="o", label=dataset)
    plt.ylabel("Attack success rate")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_realism(frame: pd.DataFrame, out_path: Path) -> None:
    subset = frame.groupby(["weight_variant", "attack"]).agg(rank=("rank", "mean")).reset_index()
    plt.figure(figsize=(10, 5))
    for attack, attack_frame in subset.groupby("attack"):
        plt.plot(attack_frame["weight_variant"], attack_frame["rank"], marker="o", label=attack)
    plt.xticks(rotation=45)
    plt.ylabel("Average rank")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
