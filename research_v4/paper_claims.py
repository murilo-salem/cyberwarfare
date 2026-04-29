from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class ClaimDefinition:
    claim_id: str
    claim: str
    evidence_metric: str
    direction: str
    threshold: float
    test_selector: str


CLAIMS = [
    ClaimDefinition(
        "C1",
        "Desempenho limpo e robustez não são equivalentes; o ranking operacional diverge do ranking legado em pelo menos um dataset.",
        "ranking_divergence",
        "greater",
        0.0,
        "derived",
    ),
    ClaimDefinition(
        "C2",
        "PGD é o ataque mais efetivo em média, mas não o mais realista.",
        "pgd_effective_not_realistic",
        "greater",
        0.0,
        "derived",
    ),
    ClaimDefinition(
        "C3",
        "Mimicry e black-box mantêm relevância por transferabilidade não trivial.",
        "mimicry_blackbox_transferability",
        "greater",
        0.02,
        "derived",
    ),
    ClaimDefinition(
        "C4",
        "Adversarial training mixed melhora robustez média sem colapsar o recall limpo.",
        "mixed_advtrain_gain",
        "greater",
        0.0,
        "derived",
    ),
    ClaimDefinition(
        "C5",
        "Feature hardening top-3 reduz ASR sob PGD na maioria dos datasets.",
        "hardening_top3_gain",
        "greater",
        0.0,
        "derived",
    ),
    ClaimDefinition(
        "C6",
        "Há datasets em que baixa detectabilidade base pesa mais que a fragilidade adversarial.",
        "difficulty_vs_fragility_split",
        "greater",
        0.0,
        "derived",
    ),
]


def claim_status(effect: float, pvalue: float | None, threshold: float) -> str:
    if pvalue is not None and pvalue <= 0.05 and effect > threshold:
        return "supported"
    if effect > threshold:
        return "trend-only"
    return "not_supported"


def build_claims_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
