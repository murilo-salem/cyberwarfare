from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from cyberwarfare.framework import ExperimentConfig, ExperimentRunner, ThreatModel, compute_metrics
from research_v5.adaptive_defense import AdaptiveDefenseConfig, adaptive_threshold
from research_v5.common_v5 import DATASET_CONFIGS, OUTPUT_ROOT, clone_config, ensure_dir, load_v4_benchmark, load_v4_defense_config, load_v2_summary, load_yaml
from research_v5.drift import apply_drift, list_drifts
from research_v5.executable_attacks import list_procedural_attacks, procedural_attack


SEQUENCE_MODELS = {"lstm_autoencoder", "gru_detector", "transformer_encoder"}


@dataclass
class Candidate:
    dataset: str
    candidate_name: str
    source: str
    base_model_name: str
    training_variant: str
    config: dict[str, Any]
    use_adversarial_training: bool


def _lighten_config(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = clone_config(cfg)
    cfg["dataset"]["max_rows"] = int(min(int(cfg["dataset"].get("max_rows", 12000)), 12000))
    cfg["analysis"]["compare_adversarial_training"] = False
    cfg["analysis"]["transferability"] = False
    for model in cfg["models"]:
        if "epochs" in model:
            model["epochs"] = int(min(int(model["epochs"]), 2))
        if "batch_size" in model:
            model["batch_size"] = int(min(int(model["batch_size"]), 256))
    for member in cfg.get("robustness", {}).get("ensemble", {}).get("members", []):
        if "epochs" in member:
            member["epochs"] = int(min(int(member["epochs"]), 2))
    return cfg


def _candidate_from_benchmark_row(dataset: str, row: pd.Series, candidate_name: str) -> Candidate:
    cfg = _lighten_config(load_yaml(DATASET_CONFIGS[dataset]))
    model_name = str(row["model"]).split(":")[0].replace("+ensemble", "")
    cfg["models"] = [model for model in cfg["models"] if model["name"] == model_name]
    cfg["experiment_name"] = f"{dataset}_{candidate_name}"
    cfg["output_dir"] = str(OUTPUT_ROOT / "cache")
    if row["training_variant"] == "adversarial_trained":
        cfg["robustness"]["adversarial_training"]["enabled"] = True
    else:
        cfg["robustness"]["adversarial_training"]["enabled"] = False
    if "+ensemble" not in str(row["model"]):
        cfg["robustness"]["ensemble"]["enabled"] = False
    return Candidate(
        dataset=dataset,
        candidate_name=candidate_name,
        source="v4_benchmark",
        base_model_name=model_name,
        training_variant=str(row["training_variant"]),
        config=cfg,
        use_adversarial_training=bool(cfg["robustness"]["adversarial_training"]["enabled"]),
    )


def _adaptive_defense_candidate(dataset: str) -> Candidate:
    cfg = _lighten_config(load_v4_defense_config(dataset))
    cfg["models"] = [model for model in cfg["models"] if model["name"] == "transformer_encoder"]
    cfg["experiment_name"] = f"{dataset}_adaptive_v5_defense"
    cfg["output_dir"] = str(OUTPUT_ROOT / "cache")
    cfg["analysis"]["compare_adversarial_training"] = False
    cfg["robustness"]["adversarial_training"]["enabled"] = True
    cfg["robustness"]["adversarial_training"]["curriculum_mode"] = "mixed"
    cfg["robustness"]["ensemble"]["enabled"] = True
    cfg["robustness"]["ensemble"]["members"] = [
        {"name": "isolation_forest", "contamination": 0.08},
        {"name": "transformer_encoder", "hidden_dim": 48, "latent_dim": 12, "epochs": 2, "use_sequences": False},
    ]
    return Candidate(
        dataset=dataset,
        candidate_name="adaptive_v5_defense",
        source="v4_defense",
        base_model_name="transformer_encoder",
        training_variant="adversarial_trained",
        config=cfg,
        use_adversarial_training=True,
    )


def select_candidates() -> list[Candidate]:
    bench = load_v4_benchmark()
    candidates: list[Candidate] = []
    for dataset, ds in bench.groupby("dataset"):
        top = ds.sort_values("paper_score_operational", ascending=False).iloc[0]
        candidates.append(_candidate_from_benchmark_row(dataset, top, "benchmark_top"))
        classical = ds[ds["model"].str.contains("isolation_forest|one_class_svm", regex=True)]
        if not classical.empty:
            candidates.append(_candidate_from_benchmark_row(dataset, classical.sort_values("paper_score_operational", ascending=False).iloc[0], "classical_baseline"))
        else:
            fallback = ds.sort_values("paper_score_operational", ascending=False).iloc[min(1, len(ds) - 1)]
            candidates.append(_candidate_from_benchmark_row(dataset, fallback, "fallback_secondary"))
        candidates.append(_adaptive_defense_candidate(dataset))
    return candidates


def train_candidate(candidate: Candidate) -> dict[str, Any]:
    config = ExperimentConfig(**candidate.config)
    runner = ExperimentRunner(config)
    features, labels, _, feature_names = runner.pipeline.build_features()
    model_cfg = candidate.config["models"][0]
    threat_model = ThreatModel(**candidate.config["robustness"].get("threat_model", {}))
    prepared = runner._prepare_data_for_model(model_cfg, features, labels, SEQUENCE_MODELS)
    drop_indices = sorted(candidate.config.get("robustness", {}).get("feature_hardening", {}).get("drop_indices", []))
    if drop_indices:
        feature_names = [name for idx, name in enumerate(feature_names) if idx not in set(drop_indices)]
    feature_names = feature_names[: prepared["x_test"].shape[-1]]
    model = runner._fit_model(model_cfg, prepared["x_train_normal"], prepared["seq_len"], threat_model, candidate.use_adversarial_training)
    clean_scores = model.score(prepared["x_test"])
    clean_pred = model.predict(prepared["x_test"])
    return {
        "candidate": candidate,
        "model": model,
        "x_test": prepared["x_test"],
        "y_test": prepared["y_test"],
        "feature_names": feature_names,
        "threat_model": threat_model,
        "benign_reference": prepared["x_train_normal"],
        "clean_scores": clean_scores,
        "clean_pred": clean_pred,
        "clean_metrics": compute_metrics(prepared["y_test"], clean_scores, clean_pred),
    }


def _attack_utility(metrics: dict[str, Any], metadata: dict[str, Any]) -> float:
    evasion = float(metrics.get("attack_success_rate", 0.0))
    functionality = float(np.clip(metadata["functionality_prior"] - 0.4 * metrics.get("functional_impact", 0.0), 0.0, 1.0))
    stealth = float(np.clip(1.0 - metrics.get("external_detectability", 0.0), 0.0, 1.0))
    cost = float(np.exp(-0.12 * metadata["latency_overhead"] - 0.08 * metadata["bandwidth_overhead"]))
    realism = float(metrics.get("attack_realism_score", 0.0))
    return 0.30 * evasion + 0.25 * functionality + 0.20 * stealth + 0.15 * cost + 0.10 * realism


def run_operational_replay(out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir = out_dir or OUTPUT_ROOT
    ensure_dir(out_dir)
    benchmark_path = out_dir / "operational_benchmark.csv"
    attacks_path = out_dir / "operational_replay_results.csv"
    drifts_path = out_dir / "drift_validation.csv"
    if benchmark_path.exists() and attacks_path.exists() and drifts_path.exists():
        return pd.read_csv(benchmark_path), pd.read_csv(attacks_path), pd.read_csv(drifts_path)
    candidates = select_candidates()
    attack_rows = []
    drift_rows = []
    benchmark_rows = []
    adaptive_cfg = AdaptiveDefenseConfig()

    for candidate in candidates:
        ctx = train_candidate(candidate)
        benchmark_rows.append(
            {
                "dataset": candidate.dataset,
                "candidate": candidate.candidate_name,
                "source": candidate.source,
                "model": candidate.base_model_name,
                "training_variant": candidate.training_variant,
                **ctx["clean_metrics"],
            }
        )
        for attack_name in list_procedural_attacks():
            x_adv, metadata = procedural_attack(attack_name, ctx["x_test"], ctx["feature_names"], ctx["benign_reference"])
            scores = ctx["model"].score(x_adv)
            preds = (scores >= getattr(ctx["model"], "threshold", 0.0)).astype(int)
            metrics = compute_metrics(
                ctx["y_test"],
                ctx["clean_scores"],
                ctx["clean_pred"],
                attack_scores=scores,
                attack_pred=preds,
                x_clean=ctx["x_test"],
                x_adv=x_adv,
                benign_reference=ctx["benign_reference"],
                threat_model=ctx["threat_model"],
            )
            utility = _attack_utility(metrics, metadata)
            attack_rows.append(
                {
                    "dataset": candidate.dataset,
                    "candidate": candidate.candidate_name,
                    "model": candidate.base_model_name,
                    "training_variant": candidate.training_variant,
                    "attack": attack_name,
                    "attack_utility_under_constraints": utility,
                    **metadata,
                    **metrics,
                }
            )
            for drift_name in list_drifts():
                x_drift, drift_meta = apply_drift(drift_name, ctx["x_test"], ctx["feature_names"])
                x_adv_drift, adv_drift_meta = procedural_attack(attack_name, x_drift, ctx["feature_names"], ctx["benign_reference"])
                drift_scores = ctx["model"].score(x_adv_drift)
                drift_preds_static = (drift_scores >= getattr(ctx["model"], "threshold", 0.0)).astype(int)
                adapted_threshold, defense_meta = adaptive_threshold(ctx["model"], ctx["benign_reference"], x_drift, adaptive_cfg)
                drift_preds_adapt = (drift_scores >= adapted_threshold).astype(int)
                static_metrics = compute_metrics(
                    ctx["y_test"],
                    ctx["clean_scores"],
                    ctx["clean_pred"],
                    attack_scores=drift_scores,
                    attack_pred=drift_preds_static,
                    x_clean=x_drift,
                    x_adv=x_adv_drift,
                    benign_reference=ctx["benign_reference"],
                    threat_model=ctx["threat_model"],
                )
                adapt_metrics = compute_metrics(
                    ctx["y_test"],
                    ctx["clean_scores"],
                    ctx["clean_pred"],
                    attack_scores=drift_scores,
                    attack_pred=drift_preds_adapt,
                    x_clean=x_drift,
                    x_adv=x_adv_drift,
                    benign_reference=ctx["benign_reference"],
                    threat_model=ctx["threat_model"],
                )
                drift_rows.append(
                    {
                        "dataset": candidate.dataset,
                        "candidate": candidate.candidate_name,
                        "model": candidate.base_model_name,
                        "attack": attack_name,
                        "drift": drift_name,
                        "mode": "static",
                        **drift_meta["drift"],
                        **adv_drift_meta,
                        **static_metrics,
                    }
                )
                drift_rows.append(
                    {
                        "dataset": candidate.dataset,
                        "candidate": candidate.candidate_name,
                        "model": candidate.base_model_name,
                        "attack": attack_name,
                        "drift": drift_name,
                        "mode": "adaptive",
                        **drift_meta["drift"],
                        **adv_drift_meta,
                        **defense_meta,
                        **adapt_metrics,
                    }
                )

    benchmark = pd.DataFrame(benchmark_rows)
    attacks = pd.DataFrame(attack_rows)
    drifts = pd.DataFrame(drift_rows)
    benchmark.to_csv(benchmark_path, index=False)
    attacks.to_csv(attacks_path, index=False)
    drifts.to_csv(drifts_path, index=False)
    attack_summary = attacks.groupby("attack", as_index=False).agg(
        attack_success_rate=("attack_success_rate", "mean"),
        attack_realism_score=("attack_realism_score", "mean"),
        evasion_cost=("evasion_cost", "mean"),
        attack_utility_under_constraints=("attack_utility_under_constraints", "mean"),
        functional_impact=("functional_impact", "mean"),
    )
    attack_summary.to_csv(out_dir / "executable_attack_comparison.csv", index=False)
    adaptive_summary = (
        drifts[drifts["candidate"] == "adaptive_v5_defense"]
        .groupby(["dataset", "mode"], as_index=False)
        .agg(
            attack_recall=("attack_recall", "mean"),
            attack_success_rate=("attack_success_rate", "mean"),
            robustness_gap=("robustness_gap", "mean"),
            evasion_cost=("evasion_cost", "mean"),
        )
    )
    adaptive_summary.to_csv(out_dir / "adaptive_defense_comparison.csv", index=False)
    return benchmark, attacks, drifts
