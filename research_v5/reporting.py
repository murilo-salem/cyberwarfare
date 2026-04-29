from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from research_v5.common_v5 import OUTPUT_ROOT, PAPER_FIGURES, PAPER_TABLES, ensure_dir


def _write_table(frame: pd.DataFrame, name: str) -> None:
    ensure_dir(PAPER_TABLES)
    frame.to_csv(PAPER_TABLES / f"{name}.csv", index=False)
    try:
        text = frame.to_markdown(index=False)
    except Exception:
        header = "| " + " | ".join(map(str, frame.columns)) + " |"
        sep = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
        body = ["| " + " | ".join(map(str, row)) + " |" for row in frame.astype(str).itertuples(index=False, name=None)]
        text = "\n".join([header, sep, *body])
    (PAPER_TABLES / f"{name}.md").write_text(text, encoding="utf-8")


def _save_fig(fig: plt.Figure, name: str) -> None:
    ensure_dir(PAPER_FIGURES)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(PAPER_FIGURES / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def export_tables(benchmark: pd.DataFrame, attacks: pd.DataFrame, drift: pd.DataFrame, cross_domain: pd.DataFrame, claims: pd.DataFrame) -> None:
    _write_table(benchmark, "operational_benchmark")
    _write_table(attacks, "executable_attack_comparison")
    _write_table(drift, "adaptive_defense_comparison")
    _write_table(cross_domain, "cross_domain_results")
    _write_table(claims, "operational_claims")


def plot_operational_vs_benchmark(benchmark: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    top = benchmark.groupby(["dataset", "candidate"], as_index=False).agg(attack_recall=("attack_recall", "mean"), attack_utility_under_constraints=("attack_utility_under_constraints", "mean"))
    for _, row in top.iterrows():
        ax.scatter(row["attack_recall"], row["attack_utility_under_constraints"], s=120)
        ax.annotate(f"{row['dataset']}:{row['candidate']}", (row["attack_recall"], row["attack_utility_under_constraints"]), fontsize=7)
    ax.set_xlabel("attack_recall")
    ax.set_ylabel("attack_utility_under_constraints")
    ax.set_title("Operational robustness vs utility")
    _save_fig(fig, "operational_robustness_vs_utility")


def plot_attack_utility(attacks: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(attacks["attack"], attacks["attack_utility_under_constraints"])
    ax.set_ylabel("attack_utility_under_constraints")
    ax.set_title("Executable attack utility")
    _save_fig(fig, "executable_attack_utility")


def plot_adaptive_defense(drift: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = drift.pivot(index="dataset", columns="mode", values="attack_recall").fillna(0.0)
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("attack_recall")
    ax.set_title("Adaptive defense under drift")
    _save_fig(fig, "adaptive_defense_under_drift")


def plot_cross_domain(cross_domain: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = cross_domain["source_dataset"] + "->" + cross_domain["target_dataset"] + ":" + cross_domain["model"]
    ax.bar(labels, cross_domain["attack_recall"])
    ax.set_ylabel("attack_recall")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_title("Cross-domain operational robustness")
    _save_fig(fig, "cross_domain_operational")
