from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from research_v4.common_v4 import DATASET_ORDER, OUTPUT_ROOT, V2_OUTPUT_ROOT, ensure_dir, load_multi_seed_metrics
from research_v4.scoring import apply_operational_score, export_rankings, summarize_score_sensitivity


def _baseline_rows(multi_seed: pd.DataFrame) -> pd.DataFrame:
    attack = multi_seed[multi_seed["attack"] == "pgd"].copy()
    clean = multi_seed[multi_seed["attack"] == "clean"][["dataset", "seed", "model", "recall", "auc"]].rename(columns={"recall": "clean_recall", "auc": "clean_auc"})
    transfer = []
    for dataset in DATASET_ORDER:
        path = V2_OUTPUT_ROOT / f"{dataset}_v2" / "transferability.csv"
        frame = pd.read_csv(path)
        temp = frame.groupby("target_model", as_index=False)["transfer_attack_success_rate"].mean().rename(
            columns={"target_model": "model", "transfer_attack_success_rate": "transferability"}
        )
        temp["dataset"] = dataset
        transfer.append(temp)
    transfer_frame = pd.concat(transfer, ignore_index=True)
    merged = attack.merge(clean, on=["dataset", "seed", "model"], how="left")
    merged = merged.merge(transfer_frame, on=["dataset", "model"], how="left")
    return merged


def _select_candidates(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASET_ORDER:
        ds = scored[scored["dataset"] == dataset]
        if ds.empty:
            continue
        best_clean_transformer = ds[ds["model"].str.contains("transformer_encoder") & (ds["training_variant"] == "standard")].nlargest(1, "clean_recall")
        best_adv_transformer = ds[ds["model"].str.contains("transformer_encoder") & (ds["training_variant"] == "adversarial_trained")].nlargest(1, "paper_score_operational")
        classical = ds[ds["model"].str.contains("isolation_forest|one_class_svm", regex=True)].nlargest(1, "paper_score_operational")
        combined = pd.concat([best_clean_transformer, best_adv_transformer, classical], ignore_index=True)
        rows.append(combined)
    return pd.concat(rows, ignore_index=True).drop_duplicates(subset=["dataset", "model"])


def build_final_benchmark(out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(out_dir)
    multi_seed = load_multi_seed_metrics()
    baseline = _baseline_rows(multi_seed)
    scored = apply_operational_score(baseline)
    export_rankings(scored, out_dir)
    summarize_score_sensitivity(baseline, out_dir)

    selected = _select_candidates(scored)
    selected["source"] = "v3_stats_suite"
    selected = selected[[
        "dataset", "model", "training_variant", "clean_recall", "attack_recall", "delta_recall",
        "clean_auc", "attack_auc", "attack_success_rate", "robustness_gap", "evasion_cost",
        "attack_realism_score", "transferability", "exploitability_index", "paper_score_operational", "legacy_score", "source"
    ]]
    by_dataset = (
        selected.sort_values(["dataset", "paper_score_operational"], ascending=[True, False])
        .reset_index(drop=True)
    )
    global_benchmark = (
        by_dataset.groupby(["dataset"], as_index=False)
        .head(3)
        .reset_index(drop=True)
    )
    global_benchmark.to_csv(out_dir / "final_benchmark.csv", index=False)
    by_dataset.to_csv(out_dir / "final_benchmark_by_dataset.csv", index=False)
    print(json.dumps({"status": "ok", "rows": len(global_benchmark)}, indent=2))
    return global_benchmark, by_dataset


if __name__ == "__main__":
    build_final_benchmark()
