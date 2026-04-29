from __future__ import annotations

import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_v3.analysis.common import OUTPUT_ROOT, V3_ROOT
from research_v3.analysis.figures import export_tables


def main() -> None:
    tables = {
        "table1_datasets_models": pd.read_csv(OUTPUT_ROOT / "stats_suite" / "multi_seed_metrics.csv")[["dataset", "model"]].drop_duplicates().sort_values(["dataset", "model"]),
        "table2_clean_vs_attack": pd.read_csv(OUTPUT_ROOT / "stats_suite" / "multi_seed_metrics.csv"),
        "table3_robustness_gap_ci": pd.read_csv(OUTPUT_ROOT / "stats_suite" / "metrics_with_ci.csv"),
        "table4_transferability": pd.concat([pd.read_csv(Path("outputs") / name / "transferability.csv").assign(dataset=name) for name in ["cicids2017_v2", "cicids2018_v2", "unsw_nb15_v2", "ton_iot_v2", "nab_v2"]], ignore_index=True),
        "table5_adv_training_gain": pd.read_csv(OUTPUT_ROOT / "ablation_suite" / "ablation_adv_training.csv"),
        "table6_feature_sensitivity_hardening": pd.read_csv(OUTPUT_ROOT / "ablation_suite" / "feature_hardening_ablation.csv"),
    }
    export_tables(tables, V3_ROOT / "paper_tables")


if __name__ == "__main__":
    main()
