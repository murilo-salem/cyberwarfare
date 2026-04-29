from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cyberwarfare.framework import DataPipeline, build_model, compute_metrics
from research_v5.common_v5 import DATASET_CONFIGS, OUTPUT_ROOT, ensure_dir, load_yaml
from research_v5.executable_attacks import procedural_attack


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _load_raw(dataset: str) -> pd.DataFrame:
    cfg = load_yaml(DATASET_CONFIGS[dataset])
    dp = DataPipeline(cfg["dataset"], cfg["preprocessing"], seed=7)
    frame = dp.load().copy()
    return frame


def _aligned_pair(source: str, target: str, max_rows: int = 12000) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = _load_raw(source)
    right = _load_raw(target)
    if len(left) > max_rows:
        left = left.sample(n=max_rows, random_state=7)
    if len(right) > max_rows:
        right = right.sample(n=max_rows, random_state=7)
    left = left.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    right = right.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    combined = pd.concat([left.assign(_domain=source), right.assign(_domain=target)], ignore_index=True)
    labels = combined["label"].astype(int).reset_index(drop=True)
    domains = combined["_domain"].astype(str).reset_index(drop=True)
    combined = combined.drop(columns=[col for col in combined.columns if _normalize(col) in {"label", "predfinedsplit", "predefinedsplit"}], errors="ignore")
    combined = combined.drop(columns=["_domain"], errors="ignore")
    cat_cols = [col for col in combined.columns if combined[col].dtype == "object" or str(combined[col].dtype).startswith("bool")]
    combined = pd.get_dummies(combined, columns=cat_cols, dummy_na=True)
    combined.columns = [_normalize(col) for col in combined.columns]
    src_mask = domains == source
    tgt_mask = ~src_mask
    features = combined.copy()
    source_frame = features.loc[src_mask].copy()
    target_frame = features.loc[tgt_mask].copy()
    source_frame["label"] = labels.loc[src_mask].to_numpy()
    target_frame["label"] = labels.loc[tgt_mask].to_numpy()
    return source_frame.reset_index(drop=True), target_frame.reset_index(drop=True)


def _train_eval_pair(source: str, target: str, model_name: str) -> dict[str, Any]:
    src, tgt = _aligned_pair(source, target)
    feature_frame_train = src.drop(columns=["label"]).copy()
    feature_frame_test = tgt.drop(columns=["label"]).copy()
    valid = (feature_frame_train.notna().all(axis=0)) & (feature_frame_test.notna().all(axis=0))
    valid &= (feature_frame_train.std(axis=0, ddof=0) > 0)
    valid &= (feature_frame_test.std(axis=0, ddof=0) > 0)
    feature_frame_train = feature_frame_train.loc[:, valid]
    feature_frame_test = feature_frame_test.loc[:, feature_frame_train.columns]
    feature_names = list(feature_frame_train.columns)
    x_train = feature_frame_train.to_numpy(dtype=np.float32)
    y_train = src["label"].to_numpy(dtype=int)
    x_test = feature_frame_test.to_numpy(dtype=np.float32)
    y_test = tgt["label"].to_numpy(dtype=int)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)
    x_train = np.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
    x_test = np.nan_to_num(x_test, nan=0.0, posinf=0.0, neginf=0.0)
    x_train_normal = x_train[y_train == 0]
    cfg = {"name": model_name, "hidden_dim": 64, "latent_dim": 16, "epochs": 2, "batch_size": 256, "contamination": 0.08}
    model = build_model(cfg, input_dim=x_train.shape[1], seq_len=1, seed=7)
    model.fit(x_train_normal)
    model.calibrate_threshold(x_train_normal, contamination=0.05)
    clean_scores = model.score(x_test)
    clean_pred = model.predict(x_test)
    metrics = compute_metrics(y_test, clean_scores, clean_pred)
    attack_name = "traffic_shaping"
    x_adv, meta = procedural_attack(attack_name, x_test, feature_names, x_train_normal)
    adv_scores = model.score(x_adv)
    adv_pred = model.predict(x_adv)
    attack_metrics = compute_metrics(y_test, clean_scores, clean_pred, adv_scores, adv_pred, x_test, x_adv, x_train_normal, None)
    return {
        "source_dataset": source,
        "target_dataset": target,
        "model": model_name,
        "attack": attack_name,
        "clean_recall": metrics["recall"],
        "clean_auc": metrics["auc"],
        "attack_recall": attack_metrics["attack_recall"],
        "attack_auc": attack_metrics["attack_auc"],
        "attack_success_rate": attack_metrics["attack_success_rate"],
        "robustness_gap": attack_metrics["robustness_gap"],
        "evasion_cost": attack_metrics["evasion_cost"],
    }


def run_cross_domain(out_dir: Path | None = None) -> pd.DataFrame:
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(out_dir)
    rows = []
    for source, target in [("cicids2017", "cicids2018"), ("cicids2018", "cicids2017")]:
        for model_name in ["isolation_forest", "transformer_encoder"]:
            rows.append(_train_eval_pair(source, target, model_name))
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "cross_domain_results.csv", index=False)
    return frame
