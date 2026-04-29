from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common_v4 import DATASET_ORDER, OUTPUT_ROOT, ensure_dir, load_v2_feature_sensitivity, load_v2_summary, save_json


SUSPICIOUS_PATTERNS = {
    "label_like": re.compile(r"(?:^|_)(label|class|target|attack_cat|malicious|benign)(?:$|_)", re.I),
    "identifier_like": re.compile(r"(?:^|_)(id|series|file|path|name|uri|host|ip|port)(?:$|_)", re.I),
    "non_manipulable_like": re.compile(r"(?:^|_)(src_ip|dst_ip|timestamp|flow_id|series_id|file_name)(?:$|_)", re.I),
}


def _flag_feature(name: str, mean_abs_delta: float, dominance_share: float) -> tuple[str, list[str]]:
    reasons: list[str] = []
    decision = "keep"
    for label, pattern in SUSPICIOUS_PATTERNS.items():
        if pattern.search(name):
            reasons.append(label)
    if dominance_share >= 0.45:
        reasons.append("dominant_sensitivity_share")
    if mean_abs_delta >= 0.18:
        reasons.append("high_attack_delta")
    if any(reason in reasons for reason in ["label_like"]):
        decision = "drop"
    elif reasons:
        decision = "review"
    return decision, reasons


def run_feature_audit(out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(out_dir)
    rows = []
    summary_rows = []
    for dataset in DATASET_ORDER:
        summary = load_v2_summary(dataset)
        feature_names = summary["feature_names"]
        feat = load_v2_feature_sensitivity(dataset)
        grouped = feat.groupby("feature", as_index=False)["mean_abs_delta"].mean()
        total_delta = float(grouped["mean_abs_delta"].sum()) + 1e-9
        grouped["dominance_share"] = grouped["mean_abs_delta"] / total_delta
        seen = set(grouped["feature"])
        for feature in feature_names:
            if feature not in seen:
                grouped.loc[len(grouped)] = {"feature": feature, "mean_abs_delta": 0.0, "dominance_share": 0.0}
        grouped["dataset"] = dataset
        grouped["decision"], grouped["reasons"] = zip(*[
            _flag_feature(str(feature), float(delta), float(share))
            for feature, delta, share in zip(grouped["feature"], grouped["mean_abs_delta"], grouped["dominance_share"])
        ])
        grouped["reason_text"] = grouped["reasons"].apply(lambda items: ",".join(items) if items else "")
        rows.extend(grouped[["dataset", "feature", "mean_abs_delta", "dominance_share", "decision", "reason_text"]].to_dict(orient="records"))
        counts = grouped["decision"].value_counts().to_dict()
        summary_rows.append(
            {
                "dataset": dataset,
                "n_features": int(len(grouped)),
                "keep": int(counts.get("keep", 0)),
                "review": int(counts.get("review", 0)),
                "drop": int(counts.get("drop", 0)),
                "top_dominance_share": float(grouped["dominance_share"].max()),
                "top_feature": str(grouped.sort_values("dominance_share", ascending=False).iloc[0]["feature"]),
            }
        )
    detail = pd.DataFrame(rows).sort_values(["dataset", "decision", "dominance_share"], ascending=[True, True, False]).reset_index(drop=True)
    summary_frame = pd.DataFrame(summary_rows)
    detail.to_csv(out_dir / "feature_audit_report.csv", index=False)
    summary_frame.to_csv(out_dir / "feature_audit_summary.csv", index=False)
    save_json(out_dir / "feature_audit_report.json", {
        "datasets": summary_rows,
        "flags": detail.to_dict(orient="records"),
        "patterns": {key: pattern.pattern for key, pattern in SUSPICIOUS_PATTERNS.items()},
    })
    return detail, summary_frame
