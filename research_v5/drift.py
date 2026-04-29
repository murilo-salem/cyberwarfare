from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Any

import numpy as np


@dataclass
class DriftSpec:
    name: str
    description: str
    severity: float


DRIFTS = [
    DriftSpec("temporal_drift", "Increase timing spread and reduce rate stability.", 0.12),
    DriftSpec("sensor_loss", "Partial observability and noisier telemetry.", 0.09),
    DriftSpec("load_shift", "Higher load regime with altered bytes/rate statistics.", 0.15),
]


def _match(feature_names: list[str], patterns: list[str]) -> list[int]:
    return [idx for idx, name in enumerate(feature_names) if any(re.search(pattern, str(name).lower()) for pattern in patterns)]


def apply_drift(name: str, x: np.ndarray, feature_names: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    base = x.copy()
    time_idx = _match(feature_names, [r"dur", r"time", r"iat", r"jit", r"rtt"])
    rate_idx = _match(feature_names, [r"rate", r"load", r"bytes/s", r"pkts/s"])
    volume_idx = _match(feature_names, [r"bytes", r"len", r"pkt", r"packets", r"count"])
    variance_idx = _match(feature_names, [r"std", r"var", r"burst", r"loss"])
    out = base.copy()

    def write(idxs, fn):
        if not idxs:
            return
        if out.ndim == 2:
            out[:, idxs] = fn(out[:, idxs])
        else:
            out[:, :, idxs] = fn(out[:, :, idxs])

    if name == "temporal_drift":
        write(time_idx, lambda arr: arr * 1.12)
        write(rate_idx, lambda arr: arr * 0.92)
    elif name == "sensor_loss":
        write(variance_idx, lambda arr: arr * 1.08)
        write(volume_idx[: max(1, len(volume_idx) // 4)], lambda arr: arr * 0.0)
    elif name == "load_shift":
        write(volume_idx + rate_idx, lambda arr: arr * 1.15)
        write(time_idx, lambda arr: arr * 0.95)
    out = np.clip(out, base - 0.22, base + 0.22)
    drift = next(item for item in DRIFTS if item.name == name)
    return out, {"drift": asdict(drift)}


def list_drifts() -> list[str]:
    return [item.name for item in DRIFTS]
