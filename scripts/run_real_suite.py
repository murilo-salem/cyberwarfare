from __future__ import annotations

import json
from pathlib import Path

from cyberwarfare.framework import ExperimentConfig, ExperimentRunner


CONFIGS = [
    "configs/cicids2017_real.yaml",
    "configs/cicids2018_real.yaml",
    "configs/unsw_nb15_real.yaml",
    "configs/ton_iot_real.yaml",
    "configs/nab_real.yaml",
]


def main() -> None:
    results = []
    for config_path in CONFIGS:
        config = ExperimentConfig.load(config_path)
        result = ExperimentRunner(config).run()
        results.append({"config": config_path, "output_dir": result["output_dir"], "rows": len(result["rows"])})
    suite_path = Path("outputs") / "real_suite_summary.json"
    suite_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
