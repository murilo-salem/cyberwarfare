from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v4 import DATASET_ORDER, OUTPUT_ROOT, ensure_dir, save_json


@dataclass
class OperationalScoreConfig:
    min_clean_recall: float = 0.30
    min_attack_recall: float = 0.20
    w_clean_recall: float = 0.28
    w_attack_recall: float = 0.30
    w_auc: float = 0.12
    w_gap: float = 0.10
    w_cost: float = 0.08
    w_realism: float = 0.07
    w_transfer: float = 0.05
    low_recall_penalty: float = 0.45
    extreme_low_recall_penalty: float = 0.35


def _safe_norm(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = series.astype(float)
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-12:
        out = pd.Series(np.ones(len(values)), index=series.index)
    else:
        out = (values - lo) / (hi - lo)
    return out if higher_is_better else 1.0 - out


def compute_exploitability_index(frame: pd.DataFrame) -> pd.Series:
    gap = frame["robustness_gap"].fillna(0.0).clip(lower=0.0)
    asr = frame["attack_success_rate"].fillna(0.0).clip(lower=0.0)
    realism = frame["attack_realism_score"].fillna(0.0).clip(lower=0.0)
    transfer = frame["transferability"].fillna(0.0).clip(lower=0.0)
    cost = frame["evasion_cost"].fillna(0.0)
    cost_penalty = _safe_norm(cost, higher_is_better=False)
    return 0.35 * asr + 0.30 * gap + 0.20 * realism + 0.10 * transfer + 0.05 * cost_penalty


def apply_operational_score(frame: pd.DataFrame, cfg: OperationalScoreConfig | None = None) -> pd.DataFrame:
    cfg = cfg or OperationalScoreConfig()
    scored = frame.copy()
    scored["transferability"] = scored.get("transferability", 0.0).fillna(0.0)
    scored["attack_realism_score"] = scored.get("attack_realism_score", 0.0).fillna(0.0)
    scored["clean_auc"] = scored.get("clean_auc", scored.get("auc", 0.0)).fillna(0.0)
    scored["attack_auc"] = scored.get("attack_auc", 0.0).fillna(0.0)
    scored["exploitability_index"] = compute_exploitability_index(scored)

    clean_recall_norm = scored["clean_recall"].fillna(0.0).clip(0.0, 1.0)
    attack_recall_norm = scored["attack_recall"].fillna(0.0).clip(0.0, 1.0)
    auc_norm = 0.5 * scored["clean_auc"].fillna(0.0).clip(0.0, 1.0) + 0.5 * scored["attack_auc"].fillna(0.0).clip(0.0, 1.0)
    gap_norm = 1.0 - scored["robustness_gap"].fillna(1.0).clip(-1.0, 1.0).clip(lower=0.0)
    cost_norm = _safe_norm(scored["evasion_cost"].fillna(0.0), higher_is_better=True)
    realism_norm = scored["attack_realism_score"].fillna(0.0).clip(0.0, 1.0)
    transfer_norm = scored["transferability"].fillna(0.0).clip(0.0, 1.0)

    base_score = (
        cfg.w_clean_recall * clean_recall_norm
        + cfg.w_attack_recall * attack_recall_norm
        + cfg.w_auc * auc_norm
        + cfg.w_gap * gap_norm
        + cfg.w_cost * cost_norm
        + cfg.w_realism * realism_norm
        + cfg.w_transfer * transfer_norm
    )

    low_clean_mask = clean_recall_norm < cfg.min_clean_recall
    low_attack_mask = attack_recall_norm < cfg.min_attack_recall
    extreme_mask = (clean_recall_norm < cfg.min_clean_recall * 0.5) | (attack_recall_norm < cfg.min_attack_recall * 0.5)
    penalty = np.ones(len(scored))
    penalty[low_clean_mask | low_attack_mask] -= cfg.low_recall_penalty
    penalty[extreme_mask] -= cfg.extreme_low_recall_penalty
    penalty = np.clip(penalty, 0.0, 1.0)

    scored["legacy_score"] = (
        scored["attack_recall"].fillna(0.0)
        + scored["attack_auc"].fillna(0.0)
        + 0.1 * scored["evasion_cost"].fillna(0.0)
    )
    scored["paper_score_operational_raw"] = base_score
    scored["paper_score_penalty_multiplier"] = penalty
    scored["paper_score_operational"] = scored["paper_score_operational_raw"] * penalty
    scored["score_components"] = [
        {
            "clean_recall": float(a),
            "attack_recall": float(b),
            "auc_component": float(c),
            "gap_component": float(d),
            "cost_component": float(e),
            "realism_component": float(f),
            "transfer_component": float(g),
            "penalty_multiplier": float(h),
        }
        for a, b, c, d, e, f, g, h in zip(
            clean_recall_norm,
            attack_recall_norm,
            auc_norm,
            gap_norm,
            cost_norm,
            realism_norm,
            transfer_norm,
            penalty,
        )
    ]
    return scored


def export_rankings(frame: pd.DataFrame, out_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(out_dir)
    ranked = frame.sort_values(["dataset", "paper_score_operational"], ascending=[True, False]).reset_index(drop=True)
    ranked.to_csv(out_dir / "final_model_ranking.csv", index=False)

    by_dataset = (
        ranked.groupby("dataset", as_index=False)
        .head(10)
        .reset_index(drop=True)
    )
    by_dataset.to_csv(out_dir / "final_model_ranking_by_dataset.csv", index=False)

    global_rank = (
        ranked.groupby("model", as_index=False)
        .agg(
            datasets=("dataset", "nunique"),
            mean_paper_score_operational=("paper_score_operational", "mean"),
            mean_clean_recall=("clean_recall", "mean"),
            mean_attack_recall=("attack_recall", "mean"),
            mean_asr=("attack_success_rate", "mean"),
            mean_evasion_cost=("evasion_cost", "mean"),
        )
        .sort_values("mean_paper_score_operational", ascending=False)
        .reset_index(drop=True)
    )
    global_rank.to_csv(out_dir / "final_model_ranking_global.csv", index=False)

    save_json(out_dir / "paper_score_config.json", asdict(OperationalScoreConfig()))
    return {"ranked": ranked, "by_dataset": by_dataset, "global": global_rank}


def summarize_score_sensitivity(frame: pd.DataFrame, out_dir: Path | None = None) -> pd.DataFrame:
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(out_dir)
    variants: list[tuple[str, dict[str, Any]]] = [
        ("default", {}),
        ("recall_heavy", {"w_clean_recall": 0.34, "w_attack_recall": 0.34, "w_auc": 0.08}),
        ("cost_heavy", {"w_cost": 0.14, "w_realism": 0.10, "w_transfer": 0.08}),
        ("strict_floor", {"min_clean_recall": 0.40, "min_attack_recall": 0.30}),
    ]
    rows = []
    for name, overrides in variants:
        cfg = OperationalScoreConfig(**{**asdict(OperationalScoreConfig()), **overrides})
        scored = apply_operational_score(frame, cfg)
        top = scored.sort_values(["dataset", "paper_score_operational"], ascending=[True, False]).groupby("dataset", as_index=False).head(1)
        for _, row in top.iterrows():
            rows.append({"variant": name, "dataset": row["dataset"], "model": row["model"], "score": row["paper_score_operational"]})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "paper_score_sensitivity.csv", index=False)
    return out
