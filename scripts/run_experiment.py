from __future__ import annotations

import argparse
import json

from cyberwarfare.framework import ExperimentConfig, ExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adversarial robustness experiments for cyber anomaly detection.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args = parser.parse_args()

    config = ExperimentConfig.load(args.config)
    result = ExperimentRunner(config).run()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
