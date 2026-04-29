from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from cyberwarfare.framework import ExperimentConfig, ExperimentRunner
from research_v4.common_v4 import DATASET_CONFIGS, OUTPUT_ROOT, V3_OUTPUT_ROOT, clone_config, ensure_dir, load_feature_hardening, load_json, load_v2_metrics, load_yaml, save_json


def build_v4_defense_config(dataset: str) -> dict:
    base = load_yaml(DATASET_CONFIGS[dataset])
    overlay = load_yaml(ROOT / "configs" / "v4_final_defense.yaml")
    cfg = clone_config(base)
    cfg["output_dir"] = str(OUTPUT_ROOT / "final_defense")
    cfg["experiment_name"] = f"{dataset}_v4_final_defense"
    cfg["analysis"]["transferability"] = True
    cfg["analysis"]["compare_adversarial_training"] = False
    cfg["robustness"]["adversarial_training"].update(overlay["robustness"]["adversarial_training"])
    cfg["robustness"]["ensemble"] = overlay["robustness"]["ensemble"]
    cfg["robustness"]["temporal_smoothing"] = overlay["robustness"]["temporal_smoothing"]

    hardening = pd.read_csv(V3_OUTPUT_ROOT / "ablation_suite" / "feature_hardening_ablation.csv")
    dataset_rows = hardening[(hardening["dataset"] == dataset) & (hardening["hardening"] == "drop_top3")]
    summary = load_json(ROOT / "outputs" / f"{dataset}_v2" / "summary.json")
    top_features = [item["feature"] for item in summary.get("feature_sensitivity_analysis", []) if item["attack"] == "pgd"][:3]
    feature_names = summary["feature_names"]
    cfg["robustness"]["feature_hardening"]["drop_indices"] = [feature_names.index(name) for name in top_features if name in feature_names]
    return cfg


def main() -> None:
    out_dir = OUTPUT_ROOT / "final_defense"
    ensure_dir(out_dir)
    registry = []
    compare_rows = []
    for dataset in DATASET_CONFIGS:
        metrics_path = out_dir / f"{dataset}_metrics.csv"
        config_path = out_dir / f"{dataset}_config_snapshot.json"
        output_dir = str(out_dir / f"{dataset}_v4_final_defense")
        if metrics_path.exists() and config_path.exists():
            metrics = pd.read_csv(metrics_path)
            cfg_dict = load_json(config_path)
        else:
            cfg_dict = build_v4_defense_config(dataset)
            result = ExperimentRunner(ExperimentConfig(**cfg_dict)).run()
            output_dir = result["output_dir"]
            metrics = pd.read_csv(Path(result["output_dir"]) / "metrics.csv")
            metrics.to_csv(metrics_path, index=False)
            save_json(config_path, cfg_dict)
        baseline = load_v2_metrics(dataset)
        pgd_v4 = metrics[metrics["attack"] == "pgd"]
        pgd_base = baseline[baseline["attack"] == "pgd"]
        clean_v4 = metrics[metrics["attack"] == "clean"]
        clean_base = baseline[baseline["attack"] == "clean"]
        compare_rows.append(
            {
                "dataset": dataset,
                "baseline_clean_recall": float(clean_base["recall"].mean()),
                "v4_clean_recall": float(clean_v4["recall"].mean()),
                "baseline_attack_recall": float(pgd_base["attack_recall"].mean()),
                "v4_attack_recall": float(pgd_v4["attack_recall"].mean()),
                "baseline_asr": float(pgd_base["attack_success_rate"].mean()),
                "v4_asr": float(pgd_v4["attack_success_rate"].mean()),
                "baseline_gap": float(pgd_base["robustness_gap"].mean()),
                "v4_gap": float(pgd_v4["robustness_gap"].mean()),
                "baseline_cost": float(pgd_base["evasion_cost"].mean()),
                "v4_cost": float(pgd_v4["evasion_cost"].mean()),
            }
        )
        registry.append({"dataset": dataset, "output_dir": output_dir, "config": cfg_dict["experiment_name"]})
    pd.DataFrame(compare_rows).to_csv(out_dir / "final_defense_comparison.csv", index=False)
    save_json(out_dir / "final_defense_registry.json", registry)
    print(json.dumps({"status": "ok", "datasets": len(compare_rows)}, indent=2))


if __name__ == "__main__":
    main()
