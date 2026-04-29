from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .common import OUTPUT_ROOT, bootstrap_ci, ensure_dir, save_json, write_csv


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = math.sqrt(((a.std(ddof=1) ** 2) + (b.std(ddof=1) ** 2)) / 2) if len(a) > 1 and len(b) > 1 else 0.0
    return float((a.mean() - b.mean()) / pooled) if pooled else 0.0


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    total = 0
    for x in a:
        total += np.sum(x > b) - np.sum(x < b)
    return float(total / (len(a) * len(b))) if len(a) and len(b) else 0.0


def rank_biserial_from_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    non_zero = diff[diff != 0]
    if len(non_zero) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(non_zero))
    positive = np.sum(ranks[non_zero > 0])
    negative = np.sum(ranks[non_zero < 0])
    return float((positive - negative) / (positive + negative))


def metrics_with_ci(multi_seed: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    metric_cols = [
        "robustness_gap",
        "attack_success_rate",
        "attack_realism_score",
        "evasion_cost",
        "attack_recall",
        "transfer_attack_success_rate",
        "robustness_gap_improvement",
    ]
    for col in metric_cols:
        if col not in multi_seed.columns:
            continue
        for keys, group in multi_seed.groupby(["dataset", "model", "attack"], dropna=False):
            vals = group[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            low, high = bootstrap_ci(vals)
            rows.append(
                {
                    "dataset": keys[0],
                    "model": keys[1],
                    "attack": keys[2],
                    "metric": col,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "n": int(len(vals)),
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "metrics_with_ci.csv", index=False)
    _plot_ci_errorbars(frame, out_dir / "ci_errorbar_plots.png")
    return frame


def _plot_ci_errorbars(frame: pd.DataFrame, out_path: Path) -> None:
    if frame.empty:
        return
    subset = frame[frame["metric"].isin(["robustness_gap", "attack_success_rate", "evasion_cost"])]
    if subset.empty:
        return
    metrics = list(subset["metric"].unique())
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 4 * len(metrics)))
    if len(metrics) == 1:
        axes = [axes]
    for ax, metric in zip(axes, metrics):
        metric_frame = subset[subset["metric"] == metric].head(20)
        x = np.arange(len(metric_frame))
        y = metric_frame["mean"].to_numpy()
        yerr = np.vstack([y - metric_frame["ci95_low"].to_numpy(), metric_frame["ci95_high"].to_numpy() - y])
        ax.errorbar(x, y, yerr=yerr, fmt="o")
        ax.set_xticks(x)
        ax.set_xticklabels((metric_frame["dataset"] + ":" + metric_frame["model"] + ":" + metric_frame["attack"]).tolist(), rotation=90)
        ax.set_title(metric)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def statistical_tests(seed_metrics: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    comparisons = [
        ("transformer_encoder:standard", "transformer_encoder:adversarial_trained", "attack_recall"),
        ("transformer_encoder:adversarial_trained", "isolation_forest:adversarial_trained", "attack_recall"),
        ("attack:pgd", "attack:mimicry", "attack_success_rate"),
        ("attack:pgd", "attack:fgsm", "attack_success_rate"),
        ("training:standard", "training:adversarial_trained", "robustness_gap"),
    ]
    rows = []
    for dataset, ds_frame in seed_metrics.groupby("dataset"):
        for left, right, metric in comparisons:
            left_vals, right_vals = _extract_pair(ds_frame, left, right, metric)
            if len(left_vals) < 2 or len(right_vals) < 2:
                continue
            stat, pvalue = stats.wilcoxon(left_vals, right_vals, zero_method="wilcox", alternative="two-sided")
            rows.append(
                {
                    "dataset": dataset,
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "test": "wilcoxon",
                    "statistic": float(stat),
                    "pvalue": float(pvalue),
                    "cohens_d": cohens_d(left_vals, right_vals),
                    "cliffs_delta": cliffs_delta(left_vals, right_vals),
                    "rank_biserial": rank_biserial_from_wilcoxon(left_vals, right_vals),
                }
            )
    pvals = pd.DataFrame(rows)
    if not pvals.empty:
        pvals["pvalue_bonferroni"] = np.minimum(pvals["pvalue"] * len(pvals), 1.0)
        pvals.to_csv(out_dir / "pvalues_table.csv", index=False)
    model_rank_frame = seed_metrics[seed_metrics["attack"] == "pgd"].copy()
    friedman_payload = {}
    if not model_rank_frame.empty:
        pivot = model_rank_frame.pivot_table(index=["dataset", "seed"], columns="model", values="attack_recall")
        pivot = pivot.dropna(axis=0, how="any")
        if pivot.shape[0] >= 2 and pivot.shape[1] >= 3:
            stat, pvalue = stats.friedmanchisquare(*[pivot[col].to_numpy() for col in pivot.columns])
            friedman_payload = {"statistic": float(stat), "pvalue": float(pvalue), "models": list(pivot.columns)}
            _critical_difference_diagram(pivot, out_dir / "critical_difference_diagram.png")
    payload = {"pairwise": rows, "friedman": friedman_payload}
    save_json(out_dir / "statistical_tests.json", payload)
    return pvals, payload


def _extract_pair(frame: pd.DataFrame, left: str, right: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    if left.startswith("attack:"):
        attack_left = left.split(":", 1)[1]
        attack_right = right.split(":", 1)[1]
        base = frame[(frame["model"] == "transformer_encoder:adversarial_trained")]
        pivot = base.pivot_table(index="seed", columns="attack", values=metric)
        return pivot.get(attack_left, pd.Series(dtype=float)).to_numpy(), pivot.get(attack_right, pd.Series(dtype=float)).to_numpy()
    if left.startswith("training:"):
        train_left = left.split(":", 1)[1]
        train_right = right.split(":", 1)[1]
        base = frame[(frame["base_model"] == "transformer_encoder") & (frame["attack"] == "pgd")]
        pivot = base.pivot_table(index="seed", columns="training_variant", values=metric)
        return pivot.get(train_left, pd.Series(dtype=float)).to_numpy(), pivot.get(train_right, pd.Series(dtype=float)).to_numpy()
    left_frame = frame[(frame["model"] == left) & (frame["attack"] == "pgd")].sort_values("seed")
    right_frame = frame[(frame["model"] == right) & (frame["attack"] == "pgd")].sort_values("seed")
    return left_frame[metric].to_numpy(), right_frame[metric].to_numpy()


def _critical_difference_diagram(pivot: pd.DataFrame, out_path: Path) -> None:
    ranks = pivot.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks.mean(axis=0).sort_values()
    k = len(mean_ranks)
    n = len(ranks)
    q_alpha = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}.get(k, 2.85)
    cd = q_alpha * math.sqrt(k * (k + 1) / (6 * max(n, 1)))
    plt.figure(figsize=(10, 2.5))
    y = np.ones(len(mean_ranks))
    plt.scatter(mean_ranks.values, y, s=80)
    for x, label in zip(mean_ranks.values, mean_ranks.index):
        plt.text(x, 1.02, label, rotation=45, ha="left", va="bottom")
    plt.hlines(0.9, xmin=mean_ranks.min(), xmax=mean_ranks.min() + cd, linewidth=3)
    plt.text(mean_ranks.min(), 0.82, f"CD={cd:.2f}")
    plt.yticks([])
    plt.xlabel("Average rank (higher is better)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
