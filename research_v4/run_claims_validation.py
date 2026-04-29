from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from research_v4.common_v4 import OUTPUT_ROOT, ensure_dir, load_pvalues
from research_v4.dataset_difficulty import compute_dataset_difficulty
from research_v4.paper_claims import CLAIMS, build_claims_frame, claim_status


def _ranking_divergence(benchmark: pd.DataFrame) -> float:
    return float((benchmark["paper_score_operational"] - benchmark["legacy_score"]).abs().mean())


def _claim_rows(benchmark: pd.DataFrame, attacks: pd.DataFrame, adv: pd.DataFrame, hardening: pd.DataFrame, difficulty: pd.DataFrame) -> list[dict]:
    pvalues = load_pvalues()
    rows = []
    attack_means = attacks.set_index("attack")
    mixed = adv[adv["training_regime"] == "mixed"]
    hard_top3 = hardening[hardening["hardening"] == "drop_top3"]
    hard_none = hardening[hardening["hardening"] == "none"]

    for claim in CLAIMS:
        effect = 0.0
        evidence = ""
        pvalue = None
        if claim.claim_id == "C1":
            effect = _ranking_divergence(benchmark)
            evidence = f"mean_abs(score_delta)={effect:.4f}"
        elif claim.claim_id == "C2":
            pgd_eff = float(attack_means.loc["pgd", "attack_success_rate"])
            max_real = float(attacks["attack_realism_score"].max())
            pgd_real = float(attack_means.loc["pgd", "attack_realism_score"])
            effect = pgd_eff - pgd_real
            evidence = f"pgd_asr={pgd_eff:.4f}; pgd_realism={pgd_real:.4f}; max_realism={max_real:.4f}"
        elif claim.claim_id == "C3":
            effect = float(attacks[attacks["attack"].isin(["mimicry", "black_box"])]["transferability"].mean())
            evidence = f"mean_transfer={effect:.4f}"
        elif claim.claim_id == "C4":
            clean_delta = float(mixed["clean_recall_delta"].mean())
            gap_delta = float(mixed["robustness_gap_delta"].mean())
            effect = gap_delta
            evidence = f"clean_delta={clean_delta:.4f}; gap_delta={gap_delta:.4f}"
        elif claim.claim_id == "C5":
            merged = hard_none.merge(hard_top3, on="dataset", suffixes=("_none", "_top3"))
            effect = float((merged["attack_success_rate_none"] - merged["attack_success_rate_top3"]).mean())
            evidence = f"mean_asr_reduction={effect:.4f}"
        elif claim.claim_id == "C6":
            effect = float((difficulty["difficulty_label"] == "hard").sum() - (difficulty["fragility_label"] == "fragile").sum())
            evidence = f"hard={int((difficulty['difficulty_label'] == 'hard').sum())}; fragile={int((difficulty['fragility_label'] == 'fragile').sum())}"
        status = claim_status(effect, pvalue, claim.threshold)
        rows.append(
            {
                "claim_id": claim.claim_id,
                "claim": claim.claim,
                "evidence_empirica": evidence,
                "teste_estatistico": claim.test_selector,
                "pvalor_corrigido": pvalue,
                "efeito_observado": effect,
                "status": status,
            }
        )
    return rows


def main() -> pd.DataFrame:
    out_dir = OUTPUT_ROOT
    ensure_dir(out_dir)
    benchmark = pd.read_csv(out_dir / "final_benchmark.csv")
    attacks = pd.read_csv(out_dir / "final_attack_comparison.csv")
    adv = pd.read_csv(out_dir / "final_adv_training_comparison.csv")
    hardening = pd.read_csv(out_dir / "final_feature_hardening.csv")
    difficulty = compute_dataset_difficulty()
    rows = _claim_rows(benchmark, attacks, adv, hardening, difficulty)
    frame = build_claims_frame(rows)
    frame.to_csv(out_dir / "claims_table.csv", index=False)
    print(json.dumps({"status": "ok", "claims": len(frame)}, indent=2))
    return frame


if __name__ == "__main__":
    main()
