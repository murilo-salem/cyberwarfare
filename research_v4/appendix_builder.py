from __future__ import annotations

from pathlib import Path

import pandas as pd

from .common_v4 import APPENDIX_TABLES, DATASET_ORDER, OUTPUT_ROOT, ensure_dir, load_v2_metrics, load_v2_summary, save_json


def _dataset_cards() -> pd.DataFrame:
    rows = []
    for dataset in DATASET_ORDER:
        summary = load_v2_summary(dataset)
        metrics = load_v2_metrics(dataset)
        clean = metrics[metrics["attack"] == "clean"]
        attack = metrics[metrics["attack"] != "clean"]
        rows.append(
            {
                "dataset": dataset,
                "n_features": len(summary.get("feature_names", [])),
                "threat_model_objective": summary["threat_model"]["objective"],
                "threat_model_knowledge": summary["threat_model"]["knowledge"],
                "mean_clean_recall": float(clean["recall"].mean()),
                "mean_clean_auc": float(clean["auc"].mean()),
                "mean_attack_recall": float(attack["attack_recall"].mean()),
                "mean_attack_success_rate": float(attack["attack_success_rate"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _limitations_table(feature_audit: pd.DataFrame, difficulty: pd.DataFrame) -> pd.DataFrame:
    rows = []
    audit_summary = feature_audit.groupby("dataset", as_index=False).agg(
        suspicious_features=("decision", lambda s: int((s != "keep").sum()))
    )
    merged = difficulty.merge(audit_summary, on="dataset", how="left")
    for _, row in merged.iterrows():
        notes = []
        if row["clean_recall_mean"] < 0.20:
            notes.append("low_base_recall")
        if row["suspicious_features"] > 0:
            notes.append("feature_review_needed")
        if row["fragility_adjusted_by_difficulty"] < 1.0:
            notes.append("difficulty_dominates")
        rows.append({"dataset": row["dataset"], "limitations": ",".join(notes) if notes else "none"})
    return pd.DataFrame(rows)


def build_appendix_outputs(feature_audit: pd.DataFrame, difficulty: pd.DataFrame, out_dir: Path | None = None) -> None:
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(APPENDIX_TABLES)
    dataset_cards = _dataset_cards()
    limitations = _limitations_table(feature_audit, difficulty)
    dataset_cards.to_csv(APPENDIX_TABLES / "dataset_cards.csv", index=False)
    limitations.to_csv(APPENDIX_TABLES / "limitations_methodology.csv", index=False)
    save_json(APPENDIX_TABLES / "threat_model_final.json", {
        dataset: load_v2_summary(dataset)["threat_model"] for dataset in DATASET_ORDER
    })
