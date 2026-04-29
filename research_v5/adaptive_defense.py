from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class AdaptiveDefenseConfig:
    shift_threshold: float = 0.18
    reference_fraction: float = 0.25
    contamination: float = 0.05


def compute_shift_score(reference: np.ndarray, incoming: np.ndarray) -> float:
    ref = reference.reshape(len(reference), -1)
    inc = incoming.reshape(len(incoming), -1)
    ref_mean = ref.mean(axis=0)
    inc_mean = inc.mean(axis=0)
    ref_std = ref.std(axis=0) + 1e-6
    z = np.abs((inc_mean - ref_mean) / ref_std)
    return float(np.mean(z))


def adaptive_threshold(model, x_reference: np.ndarray, incoming: np.ndarray, cfg: AdaptiveDefenseConfig | None = None) -> tuple[float, dict]:
    cfg = cfg or AdaptiveDefenseConfig()
    take = max(10, int(len(incoming) * cfg.reference_fraction))
    window = incoming[:take]
    shift_score = compute_shift_score(x_reference, window)
    threshold = float(model.threshold)
    shifted = False
    if shift_score >= cfg.shift_threshold:
        scores = model.score(window)
        threshold = float(np.quantile(scores, 1.0 - cfg.contamination))
        shifted = True
    return threshold, {"shift_score": shift_score, "shift_detected": shifted, **asdict(cfg)}
