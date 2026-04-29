from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Any

import numpy as np


TIME_PATTERNS = [r"dur", r"time", r"iat", r"inter", r"jit", r"rtt", r"synack", r"ackdat"]
RATE_PATTERNS = [r"rate", r"load", r"bytes/s", r"pkts/s", r"flow_byts", r"flow_pkts"]
VOLUME_PATTERNS = [r"bytes", r"len", r"pkt", r"packets", r"spkts", r"dpkts", r"sbytes", r"dbytes", r"count", r"totlen"]
VAR_PATTERNS = [r"std", r"var", r"burst", r"loss", r"diff"]
PERIODIC_PATTERNS = [r"rolling", r"value_diff", r"mean_3", r"mean_6", r"mean_12"]


@dataclass
class AttackProcedure:
    name: str
    description: str
    bandwidth_overhead: float
    latency_overhead: float
    functionality_prior: float
    detectability_prior: float


PROCEDURES = [
    AttackProcedure("traffic_shaping", "Smooth packet/byte rate and spread sessions over time.", 0.06, 0.10, 0.95, 0.22),
    AttackProcedure("packet_timing_manipulation", "Delay and jitter packet timing while preserving payload.", 0.01, 0.16, 0.96, 0.18),
    AttackProcedure("burst_smoothing", "Reduce burstiness and local variance of traffic bursts.", 0.03, 0.08, 0.97, 0.16),
    AttackProcedure("connection_pacing", "Throttle connection establishment and pacing.", 0.02, 0.14, 0.93, 0.17),
    AttackProcedure("beacon_randomization", "Randomize periodic beacon intervals and amplitudes.", 0.02, 0.11, 0.92, 0.20),
    AttackProcedure("session_fragmentation", "Fragment sessions to dilute packet length and count signatures.", 0.08, 0.09, 0.88, 0.26),
    AttackProcedure("protocol_padding", "Pad protocol fields/lengths under bounded overhead.", 0.12, 0.03, 0.90, 0.24),
]


def _match(feature_names: list[str], patterns: list[str]) -> list[int]:
    out = []
    for idx, name in enumerate(feature_names):
        norm = str(name).lower()
        if any(re.search(pattern, norm) for pattern in patterns):
            out.append(idx)
    return out


def _apply_indices(x: np.ndarray, idxs: list[int], fn) -> np.ndarray:
    if not idxs:
        return x
    out = x.copy()
    if out.ndim == 2:
        out[:, idxs] = fn(out[:, idxs])
    else:
        out[:, :, idxs] = fn(out[:, :, idxs])
    return out


def _clip_delta(base: np.ndarray, adv: np.ndarray, eps: float = 0.18) -> np.ndarray:
    delta = np.clip(adv - base, -eps, eps)
    return base + delta


def procedural_attack(name: str, x: np.ndarray, feature_names: list[str], benign_reference: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    base = x.copy()
    lower = {proc.name: proc for proc in PROCEDURES}
    proc = lower[name]
    time_idx = _match(feature_names, TIME_PATTERNS)
    rate_idx = _match(feature_names, RATE_PATTERNS)
    volume_idx = _match(feature_names, VOLUME_PATTERNS)
    variance_idx = _match(feature_names, VAR_PATTERNS)
    periodic_idx = _match(feature_names, PERIODIC_PATTERNS)
    ref_center = np.mean(benign_reference, axis=0, keepdims=True) if benign_reference is not None else 0.0

    adv = base.copy()
    if name == "traffic_shaping":
        adv = _apply_indices(adv, rate_idx + volume_idx, lambda arr: arr * 0.87)
        adv = _apply_indices(adv, time_idx, lambda arr: arr * 1.10)
        adv = _apply_indices(adv, variance_idx, lambda arr: arr * 0.90)
    elif name == "packet_timing_manipulation":
        adv = _apply_indices(adv, time_idx, lambda arr: arr * 1.18 + 0.03 * np.sign(arr))
        adv = _apply_indices(adv, rate_idx, lambda arr: arr * 0.92)
    elif name == "burst_smoothing":
        adv = _apply_indices(adv, variance_idx + rate_idx, lambda arr: arr * 0.82)
        adv = _apply_indices(adv, time_idx, lambda arr: arr * 1.06)
    elif name == "connection_pacing":
        adv = _apply_indices(adv, time_idx + rate_idx, lambda arr: arr * np.where(arr >= 0, 1.14, 0.88))
        adv = _apply_indices(adv, volume_idx, lambda arr: arr * 0.95)
    elif name == "beacon_randomization":
        adv = _apply_indices(adv, periodic_idx + time_idx, lambda arr: arr + 0.07 * np.sin(arr))
        adv = _apply_indices(adv, variance_idx, lambda arr: arr * 0.94)
    elif name == "session_fragmentation":
        adv = _apply_indices(adv, volume_idx, lambda arr: arr * 0.85)
        adv = _apply_indices(adv, time_idx, lambda arr: arr * 1.08)
        adv = _apply_indices(adv, rate_idx, lambda arr: arr * 0.89)
    elif name == "protocol_padding":
        adv = _apply_indices(adv, volume_idx, lambda arr: arr * 1.08)
        adv = _apply_indices(adv, variance_idx, lambda arr: arr * 0.93)
        adv = _apply_indices(adv, time_idx, lambda arr: arr * 1.03)
    if isinstance(ref_center, np.ndarray):
        adv = 0.82 * adv + 0.18 * ref_center
    adv = _clip_delta(base, adv)
    metadata = {
        **asdict(proc),
        "changed_time_features": len(time_idx),
        "changed_rate_features": len(rate_idx),
        "changed_volume_features": len(volume_idx),
        "changed_variance_features": len(variance_idx),
        "changed_periodic_features": len(periodic_idx),
    }
    return adv, metadata


def list_procedural_attacks() -> list[str]:
    return [proc.name for proc in PROCEDURES]
