from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from cyberwarfare.framework import ExperimentConfig, ExperimentRunner
from research_v3.analysis.common import DATASET_CONFIGS, OUTPUT_ROOT, SEEDS, ensure_dir, load_yaml, principal_model_subset, save_json, set_seed_in_config


def main() -> None:
    out_dir = OUTPUT_ROOT / "stats_suite"
    ensure_dir(out_dir)
    rows = []
    registry = []
    for dataset, config_path in DATASET_CONFIGS.items():
        base_cfg = principal_model_subset(load_yaml(config_path))
        for seed in SEEDS:
            exp_name = f"{dataset}_seed_{seed}"
            cfg_dict = set_seed_in_config(base_cfg, seed, exp_name, out_dir)
            config = ExperimentConfig(**cfg_dict)
            result = ExperimentRunner(config).run()
            metrics = pd.read_csv(Path(result["output_dir"]) / "metrics.csv")
            metrics["dataset"] = dataset
            metrics["seed"] = seed
            metrics["base_model"] = metrics["model"].str.split(":").str[0].str.replace("+ensemble", "", regex=False)
            metrics["training_variant"] = metrics["training_variant"].fillna("standard")
            rows.extend(metrics.to_dict(orient="records"))
            registry.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "config_path": config_path,
                    "experiment_name": exp_name,
                    "output_dir": result["output_dir"],
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "multi_seed_metrics.csv", index=False)
    save_json(out_dir / "seedwise_summary.json", registry)
    print(json.dumps(registry, indent=2))


if __name__ == "__main__":
    main()
