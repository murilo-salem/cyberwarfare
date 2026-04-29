from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from research_v3.analysis.common import OUTPUT_ROOT, ensure_dir
from research_v3.analysis.conceptual_claims import attack_axes_comparison, exploitability_analysis, feature_concentration_analysis
from research_v3.analysis.statistics import metrics_with_ci, statistical_tests


def main() -> None:
    out_dir = OUTPUT_ROOT / "stats_suite"
    ensure_dir(out_dir)
    multi_seed = pd.read_csv(out_dir / "multi_seed_metrics.csv")
    metrics_with_ci(multi_seed, out_dir)
    statistical_tests(multi_seed, out_dir)
    v2_dirs = [Path("outputs") / name for name in ["cicids2017_v2", "cicids2018_v2", "unsw_nb15_v2", "ton_iot_v2", "nab_v2"]]
    attack_axes_comparison(v2_dirs, out_dir)
    exploitability_analysis(v2_dirs, out_dir)
    feature_concentration_analysis(v2_dirs, out_dir)
    print(json.dumps({"status": "ok", "output_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
