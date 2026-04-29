from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from research_v4.appendix_builder import build_appendix_outputs
from research_v4.common_v4 import OUTPUT_ROOT, PAPER_FIGURES, PAPER_TABLES, ensure_dir, load_ablation_adv_training, load_feature_hardening, load_multi_seed_metrics
from research_v4.dataset_difficulty import compute_dataset_difficulty
from research_v4.leakage_audit import run_feature_audit
from research_v4.paper_outputs import export_final_tables, plot_adv_training, plot_attack_tradeoffs, plot_final_defense, plot_final_ranking, plot_hardening, plot_pareto, plot_pgd_budget_curve, plot_transfer_heatmap
from research_v4.run_claims_validation import main as run_claims_validation
from research_v4.run_final_defense import main as run_final_defense
from research_v4.run_paper_benchmark import build_final_benchmark
def _build_attack_tables(multi_seed: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    attack = multi_seed[multi_seed["attack"] != "clean"].copy()
    transfer_rows = []
    for dataset in attack["dataset"].unique():
        path = ROOT / "outputs" / f"{dataset}_v2" / "transferability.csv"
        transfer = pd.read_csv(path).groupby("attack", as_index=False)["transfer_attack_success_rate"].mean().rename(columns={"transfer_attack_success_rate": "transferability"})
        transfer["dataset"] = dataset
        transfer_rows.append(transfer)
    transfer = pd.concat(transfer_rows, ignore_index=True)
    grouped = (
        attack.groupby(["dataset", "attack"], as_index=False)
        .agg(
            attack_success_rate=("attack_success_rate", "mean"),
            attack_realism_score=("attack_realism_score", "mean"),
            evasion_cost=("evasion_cost", "mean"),
            plausibility_score=("plausibility_score", "mean"),
            external_detectability=("external_detectability", "mean"),
        )
        .merge(transfer, on=["dataset", "attack"], how="left")
    )
    by_dataset = (
        grouped.sort_values(["dataset", "attack"]).reset_index(drop=True)
    )
    by_dataset.to_csv(out_dir / "final_attack_comparison_by_dataset.csv", index=False)
    final = (
        grouped.groupby("attack", as_index=False)
        .agg(
            attack_success_rate=("attack_success_rate", "mean"),
            attack_realism_score=("attack_realism_score", "mean"),
            transferability=("transferability", "mean"),
            evasion_cost=("evasion_cost", "mean"),
            plausibility_operational=("plausibility_score", "mean"),
            external_detectability=("external_detectability", "mean"),
        )
        .sort_values("attack_success_rate", ascending=False)
        .reset_index(drop=True)
    )
    final.to_csv(out_dir / "final_attack_comparison.csv", index=False)
    return final, by_dataset


def _build_adv_training_table(out_dir: Path) -> pd.DataFrame:
    adv = load_ablation_adv_training()
    adv = adv.copy()
    adv["architecture"] = adv["model"].str.split(":").str[0]
    baseline = (
        adv[adv["training_regime"] == "clean"][["dataset", "architecture", "clean_recall", "attack_recall", "robustness_gap", "attack_success_rate", "attack_auc"]]
        .groupby(["dataset", "architecture"], as_index=False)
        .mean(numeric_only=True)
    )
    merged = adv.merge(
        baseline,
        on=["dataset", "architecture"],
        suffixes=("", "_baseline"),
        how="left",
    )
    merged["clean_recall_delta"] = merged["clean_recall"] - merged["clean_recall_baseline"]
    merged["attack_recall_delta"] = merged["attack_recall"] - merged["attack_recall_baseline"]
    merged["robustness_gap_delta"] = merged["robustness_gap_baseline"] - merged["robustness_gap"]
    merged["cost_delta"] = 0.0
    final = (
        merged.groupby(["dataset", "training_regime"], as_index=False)
        .agg(
            clean_recall_delta=("clean_recall_delta", "mean"),
            attack_recall_delta=("attack_recall_delta", "mean"),
            robustness_gap_delta=("robustness_gap_delta", "mean"),
            attack_success_rate=("attack_success_rate", "mean"),
            attack_auc=("attack_auc", "mean"),
            cost_delta=("cost_delta", "mean"),
        )
    )
    final.to_csv(out_dir / "final_adv_training_comparison.csv", index=False)
    return final


def _build_feature_hardening_table(out_dir: Path) -> pd.DataFrame:
    hard = load_feature_hardening()
    final = (
        hard.groupby(["dataset", "hardening"], as_index=False)
        .agg(
            clean_recall=("recall", "mean"),
            attack_recall=("attack_recall", "mean"),
            robustness_gap=("robustness_gap", "mean"),
            attack_success_rate=("attack_success_rate", "mean"),
            evasion_cost=("evasion_cost", "mean"),
        )
    )
    recommendations = []
    for dataset, chunk in final.groupby("dataset"):
        best = chunk.sort_values(["attack_success_rate", "clean_recall"], ascending=[True, False]).iloc[0]
        recommendations.append({"dataset": dataset, "recommended_hardening": best["hardening"]})
    rec = pd.DataFrame(recommendations)
    final = final.merge(rec, on="dataset", how="left")
    final.to_csv(out_dir / "final_feature_hardening.csv", index=False)
    return final


def _integrate_final_defense(out_dir: Path, benchmark_by_dataset: pd.DataFrame) -> pd.DataFrame:
    defense = pd.read_csv(out_dir / "final_defense" / "final_defense_comparison.csv")
    base_scores = (
        benchmark_by_dataset.groupby("dataset", as_index=False)
        .agg(baseline_paper_score_operational=("paper_score_operational", "max"))
    )
    defense = defense.merge(base_scores, on="dataset", how="left")
    defense["v4_paper_score_operational"] = (
        0.35 * defense["v4_clean_recall"]
        + 0.40 * defense["v4_attack_recall"]
        + 0.15 * (1.0 - defense["v4_gap"].clip(lower=0.0))
        + 0.10 * defense["v4_cost"].rank(pct=True)
    )
    defense.to_csv(out_dir / "final_defense_benchmark.csv", index=False)
    return defense


def _load_budget_curve() -> pd.DataFrame:
    return pd.read_csv(ROOT / "research_v3" / "outputs" / "ablation_suite" / "attack_budget_sweep.csv")


def main() -> None:
    out_dir = OUTPUT_ROOT
    ensure_dir(out_dir)
    ensure_dir(PAPER_TABLES)
    ensure_dir(PAPER_FIGURES)

    multi_seed = load_multi_seed_metrics()
    benchmark, benchmark_by_dataset = build_final_benchmark(out_dir)
    benchmark_scored = pd.read_csv(out_dir / "final_benchmark_by_dataset.csv")
    attack_table, attack_table_by_dataset = _build_attack_tables(multi_seed, out_dir)
    adv_training = _build_adv_training_table(out_dir)
    hardening = _build_feature_hardening_table(out_dir)
    feature_audit, _ = run_feature_audit(out_dir)
    difficulty = compute_dataset_difficulty(multi_seed, out_dir)
    run_final_defense()
    defense = _integrate_final_defense(out_dir, benchmark_scored)
    claims = run_claims_validation()
    limitations = pd.read_csv(out_dir / "feature_audit_summary.csv").merge(
        difficulty[["dataset", "diagnosis"]], on="dataset", how="left"
    )

    export_final_tables(
        main_table=benchmark_scored,
        attack_table=attack_table,
        adv_training=adv_training,
        hardening=hardening,
        claims=claims,
        limitations=limitations,
    )
    plot_pareto(benchmark_scored, benchmark_scored)
    plot_attack_tradeoffs(attack_table)
    plot_transfer_heatmap(attack_table_by_dataset)
    plot_adv_training(adv_training)
    plot_hardening(hardening)
    plot_final_defense(defense)
    plot_final_ranking(benchmark_scored)
    plot_pgd_budget_curve(_load_budget_curve())
    build_appendix_outputs(feature_audit, difficulty, out_dir)

    print(json.dumps({"status": "ok", "output_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
