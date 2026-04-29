from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common_v4 import APPENDIX_TABLES, OUTPUT_ROOT, PAPER_FIGURES, PAPER_TABLES, ensure_dir


def _export_table_variants(frame: pd.DataFrame, name: str) -> None:
    ensure_dir(PAPER_TABLES)
    frame.to_csv(PAPER_TABLES / f"{name}.csv", index=False)
    try:
        markdown = frame.to_markdown(index=False)
    except Exception:
        header = "| " + " | ".join(map(str, frame.columns)) + " |"
        sep = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
        body = ["| " + " | ".join(map(str, row)) + " |" for row in frame.astype(str).itertuples(index=False, name=None)]
        markdown = "\n".join([header, sep, *body])
    (PAPER_TABLES / f"{name}.md").write_text(markdown, encoding="utf-8")
    try:
        latex = frame.to_latex(index=False, escape=True)
        (PAPER_TABLES / f"{name}.tex").write_text(latex, encoding="utf-8")
    except Exception:
        pass


def _save_multi_format(fig: plt.Figure, name: str) -> None:
    ensure_dir(PAPER_FIGURES)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(PAPER_FIGURES / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def export_final_tables(
    main_table: pd.DataFrame,
    attack_table: pd.DataFrame,
    adv_training: pd.DataFrame,
    hardening: pd.DataFrame,
    claims: pd.DataFrame,
    limitations: pd.DataFrame,
) -> None:
    _export_table_variants(main_table, "table_main_final")
    _export_table_variants(attack_table, "table_attacks_final")
    _export_table_variants(adv_training, "table_adv_training_final")
    _export_table_variants(hardening, "table_hardening_final")
    _export_table_variants(claims, "table_claims_final")
    _export_table_variants(limitations, "table_limitations_final")


def plot_pareto(main_table: pd.DataFrame, benchmark: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].scatter(benchmark["attack_recall"], benchmark["evasion_cost"])
    axes[0].set_xlabel("attack_recall")
    axes[0].set_ylabel("evasion_cost")
    axes[0].set_title("Pareto attack_recall vs evasion_cost")

    axes[1].scatter(benchmark["attack_success_rate"], benchmark["attack_realism_score"])
    axes[1].set_xlabel("attack_success_rate")
    axes[1].set_ylabel("attack_realism_score")
    axes[1].set_title("Pareto ASR vs realism")

    axes[2].scatter(benchmark["clean_recall"], benchmark["robustness_gap"])
    axes[2].set_xlabel("clean_recall")
    axes[2].set_ylabel("robustness_gap")
    axes[2].set_title("Pareto clean_recall vs robustness_gap")
    _save_multi_format(fig, "pareto_frontiers")


def plot_attack_tradeoffs(attack_table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        attack_table["attack_realism_score"],
        attack_table["attack_success_rate"],
        c=attack_table["transferability"],
        s=150,
        cmap="viridis",
    )
    for _, row in attack_table.iterrows():
        ax.annotate(row["attack"], (row["attack_realism_score"], row["attack_success_rate"]))
    fig.colorbar(scatter, ax=ax, label="transferability")
    ax.set_xlabel("attack_realism_score")
    ax.set_ylabel("attack_success_rate")
    ax.set_title("Attack effectiveness vs realism")
    _save_multi_format(fig, "attack_effectiveness_vs_realism")


def plot_transfer_heatmap(transfer: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot = transfer.pivot(index="dataset", columns="attack", values="transferability").fillna(0.0)
    image = ax.imshow(pivot.to_numpy(), cmap="viridis", aspect="auto")
    fig.colorbar(image, ax=ax, label="transferability")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(list(pivot.columns), rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(list(pivot.index))
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    ax.set_title("Transferability heatmap")
    _save_multi_format(fig, "transferability_heatmap")


def plot_adv_training(adv_training: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for dataset, chunk in adv_training.groupby("dataset"):
        ordered = chunk.sort_values("training_regime")
        ax.plot(ordered["training_regime"], ordered["robustness_gap_delta"], marker="o", label=dataset)
    ax.set_ylabel("robustness_gap_delta")
    ax.set_title("Adversarial training gain/loss")
    ax.legend()
    _save_multi_format(fig, "adv_training_gain_loss")


def plot_hardening(hardening: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for dataset, chunk in hardening.groupby("dataset"):
        ordered = chunk.sort_values("hardening")
        ax.plot(ordered["hardening"], ordered["attack_success_rate"], marker="o", label=dataset)
    ax.set_ylabel("attack_success_rate")
    ax.set_title("Hardening ablation")
    ax.legend()
    _save_multi_format(fig, "hardening_ablation")


def plot_final_defense(defense: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.35
    x = range(len(defense))
    ax.bar([i - width / 2 for i in x], defense["baseline_paper_score_operational"], width=width, label="baseline")
    ax.bar([i + width / 2 for i in x], defense["v4_paper_score_operational"], width=width, label="v4")
    ax.set_xticks(list(x))
    ax.set_xticklabels(defense["dataset"], rotation=45)
    ax.set_ylabel("paper_score_operational")
    ax.set_title("Final V4 defense comparison")
    ax.legend()
    _save_multi_format(fig, "final_defense_comparison")


def plot_final_ranking(benchmark: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    top = benchmark.sort_values(["dataset", "paper_score_operational"], ascending=[True, False]).groupby("dataset", as_index=False).head(1)
    ax.bar(top["dataset"], top["paper_score_operational"])
    ax.set_ylabel("paper_score_operational")
    ax.set_title("Final ranking by dataset")
    for _, row in top.iterrows():
        ax.text(row["dataset"], row["paper_score_operational"], row["model"], rotation=90, ha="center", va="bottom", fontsize=8)
    _save_multi_format(fig, "final_ranking_by_dataset")


def plot_pgd_budget_curve(frame: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for dataset, chunk in frame.groupby("dataset"):
        ordered = chunk.sort_values("epsilon")
        ax.plot(ordered["epsilon"], ordered["robustness_gap"], marker="o", label=dataset)
    ax.set_xlabel("PGD epsilon")
    ax.set_ylabel("robustness_gap")
    ax.set_title("PGD budget curve")
    ax.legend()
    _save_multi_format(fig, "pgd_budget_curve")
