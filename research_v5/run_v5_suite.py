from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from research_v5.common_v5 import OUTPUT_ROOT, ensure_dir, ordered
from research_v5.cross_domain import run_cross_domain
from research_v5.operational_replay import run_operational_replay
from research_v5.reporting import export_tables, plot_adaptive_defense, plot_attack_utility, plot_cross_domain, plot_operational_vs_benchmark


def _build_operational_benchmark(attacks: pd.DataFrame, benchmark: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    summary = (
        attacks.groupby(["dataset", "candidate", "model", "training_variant"], as_index=False)
        .agg(
            attack_recall=("attack_recall", "mean"),
            attack_success_rate=("attack_success_rate", "mean"),
            robustness_gap=("robustness_gap", "mean"),
            evasion_cost=("evasion_cost", "mean"),
            attack_realism_score=("attack_realism_score", "mean"),
            attack_utility_under_constraints=("attack_utility_under_constraints", "mean"),
        )
        .merge(
            benchmark[["dataset", "candidate", "model", "training_variant", "recall", "auc"]],
            on=["dataset", "candidate", "model", "training_variant"],
            how="left",
        )
        .rename(columns={"recall": "clean_recall", "auc": "clean_auc"})
    )
    summary = ordered(summary)
    summary.to_csv(out_dir / "operational_final_benchmark.csv", index=False)
    return summary


def _claims(op_benchmark: pd.DataFrame, drifts: pd.DataFrame, cross_domain: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    top = op_benchmark.groupby("dataset", as_index=False).head(1)
    support1 = float((top["attack_utility_under_constraints"] < top["clean_recall"]).mean())
    rows.append({
        "claim_id": "V5_C1",
        "claim": "Robustez de benchmark superestima robustez operacional sob ataques executáveis.",
        "evidence": f"share_datasets_utility_below_clean={support1:.4f}",
        "status": "supported" if support1 >= 0.6 else "trend-only" if support1 > 0 else "not_supported",
    })
    adaptive = (
        drifts.groupby("mode", as_index=False)
        .agg(attack_recall=("attack_recall", "mean"), robustness_gap=("robustness_gap", "mean"))
    )
    if {"static", "adaptive"}.issubset(set(adaptive["mode"])):
        static = adaptive[adaptive["mode"] == "static"].iloc[0]
        adapt = adaptive[adaptive["mode"] == "adaptive"].iloc[0]
        delta = float(adapt["attack_recall"] - static["attack_recall"])
    else:
        delta = 0.0
    rows.append({
        "claim_id": "V5_C2",
        "claim": "Defesa adaptativa recupera parte da perda sob drift.",
        "evidence": f"adaptive_attack_recall_delta={delta:.4f}",
        "status": "supported" if delta > 0.01 else "trend-only" if delta > 0 else "not_supported",
    })
    cd_delta = float(cross_domain["robustness_gap"].mean() - op_benchmark["robustness_gap"].mean())
    rows.append({
        "claim_id": "V5_C3",
        "claim": "Robustez cross-domain é inferior à robustez in-domain operacional.",
        "evidence": f"cross_minus_in_domain_gap={cd_delta:.4f}",
        "status": "supported" if cd_delta > 0.01 else "trend-only" if cd_delta > 0 else "not_supported",
    })
    attack_leader = op_benchmark.sort_values("attack_utility_under_constraints", ascending=False).iloc[0]
    rows.append({
        "claim_id": "V5_C4",
        "claim": "A melhor configuração operacional não coincide necessariamente com a melhor configuração V4 offline.",
        "evidence": f"top_operational={attack_leader['dataset']}:{attack_leader['candidate']}:{attack_leader['model']}",
        "status": "trend-only",
    })
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "operational_claims.csv", index=False)
    return frame


def main() -> None:
    out_dir = OUTPUT_ROOT
    ensure_dir(out_dir)
    benchmark, attacks, drifts = run_operational_replay(out_dir)
    cross_domain = run_cross_domain(out_dir)
    operational_benchmark = _build_operational_benchmark(attacks, benchmark, out_dir)
    attack_table = pd.read_csv(out_dir / "executable_attack_comparison.csv")
    drift_table = pd.read_csv(out_dir / "adaptive_defense_comparison.csv")
    claims = _claims(operational_benchmark, drifts, cross_domain, out_dir)
    export_tables(operational_benchmark, attack_table, drift_table, cross_domain, claims)
    plot_operational_vs_benchmark(operational_benchmark)
    plot_attack_utility(attack_table)
    plot_adaptive_defense(drift_table)
    plot_cross_domain(cross_domain)
    print(json.dumps({"status": "ok", "output_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
