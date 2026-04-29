from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from cyberwarfare.framework import ExperimentConfig, ExperimentRunner
from research_v3.analysis.ablation import (
    summarize_adv_training,
    summarize_architecture,
    summarize_budget,
    summarize_feature_hardening,
    summarize_realism_sensitivity,
)
from research_v3.analysis.common import DATASET_CONFIGS, OUTPUT_ROOT, ensure_dir, load_summary, load_yaml, principal_model_subset, ablation_model_subset


def _run_config(cfg_dict: dict) -> pd.DataFrame:
    result = ExperimentRunner(ExperimentConfig(**cfg_dict)).run()
    return pd.read_csv(Path(result["output_dir"]) / "metrics.csv")


def main() -> None:
    out_dir = OUTPUT_ROOT / "ablation_suite"
    ensure_dir(out_dir)

    adv_training_rows = []
    architecture_rows = []
    budget_rows = []
    feature_rows = []
    realism_rows = []

    regimes = {
        "clean": {"enabled": False},
        "fgsm": {"enabled": True, "curriculum_mode": "fgsm"},
        "pgd": {"enabled": True, "curriculum_mode": "pgd"},
        "mimicry": {"enabled": True, "curriculum_mode": "mimicry"},
        "mixed": {"enabled": True, "curriculum_mode": "mixed"},
    }
    budget_sweep = [
        {"epsilon": 0.04, "steps": 2},
        {"epsilon": 0.08, "steps": 4},
        {"epsilon": 0.12, "steps": 6},
    ]

    for dataset, config_path in DATASET_CONFIGS.items():
        base_cfg = ablation_model_subset(load_yaml(config_path))
        base_cfg["output_dir"] = str(out_dir)
        base_cfg["analysis"]["transferability"] = False
        base_cfg["analysis"]["compare_adversarial_training"] = False

        for regime_name, regime_cfg in regimes.items():
            cfg = json.loads(json.dumps(base_cfg))
            cfg["experiment_name"] = f"{dataset}_advtrain_{regime_name}"
            cfg["robustness"]["adversarial_training"].update(regime_cfg)
            metrics = _run_config(cfg)
            attack_frame = metrics[metrics["attack"] != "clean"].copy()
            clean = metrics[metrics["attack"] == "clean"][["model", "recall", "auc"]].rename(columns={"recall": "clean_recall", "auc": "clean_auc"})
            merged = attack_frame.merge(clean, on="model", how="left")
            merged["dataset"] = dataset
            merged["training_regime"] = regime_name
            merged["false_positive_rate"] = 1.0 - merged["attack_accuracy"]
            adv_training_rows.extend(merged[["dataset", "model", "training_regime", "clean_recall", "attack_recall", "robustness_gap", "attack_success_rate", "clean_auc", "attack_auc", "false_positive_rate"]].to_dict(orient="records"))

        for budget in budget_sweep:
            cfg = json.loads(json.dumps(base_cfg))
            cfg["experiment_name"] = f"{dataset}_budget_eps_{str(budget['epsilon']).replace('.', '_')}"
            cfg["models"] = [model for model in cfg["models"] if model["name"] == "transformer_encoder"]
            cfg["robustness"]["adversarial_training"]["enabled"] = True
            for attack in cfg["attacks"]:
                if attack["name"] == "pgd":
                    attack.update(budget)
            metrics = _run_config(cfg)
            row = metrics[metrics["attack"] == "pgd"].iloc[0].to_dict()
            row.update({"dataset": dataset, **budget})
            budget_rows.append(row)

        summary = load_summary(Path("outputs") / f"{dataset}_v2" / "summary.json")
        feature_names = summary["feature_names"]
        top_features = [item["feature"] for item in summary.get("feature_sensitivity_analysis", []) if item["attack"] == "pgd"][:3]
        hardening_variants = {
            "none": [],
            "drop_top1": top_features[:1],
            "drop_top3": top_features[:3],
        }
        for hardening_name, feat_names in hardening_variants.items():
            cfg = json.loads(json.dumps(base_cfg))
            cfg["experiment_name"] = f"{dataset}_feature_{hardening_name}"
            cfg["models"] = [model for model in cfg["models"] if model["name"] == "transformer_encoder"]
            cfg["robustness"]["adversarial_training"]["enabled"] = True
            cfg["robustness"]["adversarial_training"]["curriculum_mode"] = "pgd"
            indices = [feature_names.index(name) for name in feat_names if name in feature_names]
            cfg["robustness"]["feature_hardening"]["drop_indices"] = indices
            metrics = _run_config(cfg)
            row = metrics[metrics["attack"] == "pgd"].iloc[0].to_dict()
            row.update({"dataset": dataset, "hardening": hardening_name})
            feature_rows.append(row)

        base_metrics = pd.read_csv(Path("outputs") / f"{dataset}_v2" / "metrics.csv")
        attack_frame = base_metrics[base_metrics["attack"] != "clean"].copy()
        weight_variants = {
            "baseline": (0.45, 0.30, 0.25),
            "plus10": (0.50, 0.30, 0.20),
            "minus10": (0.40, 0.30, 0.30),
            "no_plausibility": (0.00, 0.50, 0.50),
            "no_functional": (0.60, 0.40, 0.00),
        }
        for variant, (w_plaus, w_det, w_func) in weight_variants.items():
            temp = attack_frame.copy()
            temp["score"] = (
                w_plaus * temp["plausibility_score"]
                + w_det * (1.0 - temp["external_detectability"])
                + w_func * (1.0 - temp["functional_impact"])
            )
            rank = temp.groupby("attack")["score"].mean().rank(ascending=False, method="dense")
            for attack, attack_rank in rank.items():
                realism_rows.append({"dataset": dataset, "weight_variant": variant, "attack": attack, "rank": float(attack_rank)})

        base_metrics["dataset"] = dataset
        base_metrics["architecture"] = base_metrics["model"].str.split(":").str[0].str.replace("+ensemble", "", regex=False)
        architecture_rows.extend(base_metrics[base_metrics["attack"] == "pgd"][["dataset", "architecture", "training_variant", "attack_recall"]].to_dict(orient="records"))

    summarize_adv_training(pd.DataFrame(adv_training_rows), out_dir)
    summarize_architecture(pd.DataFrame(architecture_rows), out_dir)
    summarize_budget(pd.DataFrame(budget_rows), out_dir)
    summarize_feature_hardening(pd.DataFrame(feature_rows), out_dir)
    summarize_realism_sensitivity(pd.DataFrame(realism_rows), out_dir)
    print(json.dumps({"status": "ok", "output_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
