from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from cyberwarfare.framework import ExperimentConfig, ExperimentRunner
from research_v3.analysis.common import DATASET_CONFIGS, OUTPUT_ROOT, ensure_dir, load_summary, load_yaml, save_json


def main() -> None:
    out_dir = OUTPUT_ROOT / "defensive_v21"
    ensure_dir(out_dir)
    rows = []
    for dataset, config_path in DATASET_CONFIGS.items():
        base_cfg = load_yaml(config_path)
        base_cfg["output_dir"] = str(out_dir)
        base_cfg["experiment_name"] = f"{dataset}_defensive_v21"
        base_cfg["models"] = [model for model in base_cfg["models"] if model["name"] in {"isolation_forest", "transformer_encoder"}]
        base_cfg["models"].sort(key=lambda item: 0 if item["name"] == "transformer_encoder" else 1)
        for model in base_cfg["models"]:
            if model["name"] == "transformer_encoder":
                model["use_sequences"] = False
        base_cfg["robustness"]["adversarial_training"]["enabled"] = True
        base_cfg["robustness"]["adversarial_training"]["curriculum_mode"] = "mixed"
        summary = load_summary(Path("outputs") / f"{dataset}_v2" / "summary.json")
        top_features = [item["feature"] for item in summary.get("feature_sensitivity_analysis", []) if item["attack"] == "pgd"][:3]
        feature_names = summary["feature_names"]
        base_cfg["robustness"]["feature_hardening"]["drop_indices"] = [feature_names.index(name) for name in top_features if name in feature_names]
        base_cfg["robustness"]["ensemble"]["enabled"] = True
        base_cfg["robustness"]["ensemble"]["members"] = [
            {"name": "transformer_encoder", "hidden_dim": 48, "latent_dim": 12, "epochs": 2, "use_sequences": False},
            {"name": "isolation_forest", "contamination": 0.08},
        ]
        result = ExperimentRunner(ExperimentConfig(**base_cfg)).run()
        v21_metrics = pd.read_csv(Path(result["output_dir"]) / "metrics.csv")
        baseline_metrics = pd.read_csv(Path("outputs") / f"{dataset}_v2" / "metrics.csv")
        compare = {
            "dataset": dataset,
            "v2_attack_success_rate": float(baseline_metrics[baseline_metrics["attack"] == "pgd"]["attack_success_rate"].mean()),
            "v21_attack_success_rate": float(v21_metrics[v21_metrics["attack"] == "pgd"]["attack_success_rate"].mean()),
            "v2_robustness_gap": float(baseline_metrics[baseline_metrics["attack"] == "pgd"]["robustness_gap"].mean()),
            "v21_robustness_gap": float(v21_metrics[v21_metrics["attack"] == "pgd"]["robustness_gap"].mean()),
            "v2_clean_recall": float(baseline_metrics[baseline_metrics["attack"] == "clean"]["recall"].mean()),
            "v21_clean_recall": float(v21_metrics[v21_metrics["attack"] == "clean"]["recall"].mean()),
            "v2_mimicry_transferability": float(pd.read_csv(Path("outputs") / f"{dataset}_v2" / "transferability.csv").query("attack == 'mimicry'")["transfer_attack_success_rate"].mean()),
            "v21_operational_cost": float(v21_metrics[v21_metrics["attack"] == "pgd"]["evasion_cost"].mean()),
        }
        rows.append(compare)
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "defensive_v21_comparison.csv", index=False)
    summary = frame.to_dict(orient="records")
    save_json(out_dir / "v21_vs_v2_summary.json", summary)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.plot(frame["dataset"], frame["v2_attack_success_rate"], marker="o", label="v2 attack_success_rate")
    plt.plot(frame["dataset"], frame["v21_attack_success_rate"], marker="o", label="v2.1 attack_success_rate")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "v21_vs_v2_summary.png", dpi=160)
    plt.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
