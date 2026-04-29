from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_v3.analysis.common import OUTPUT_ROOT, V3_ROOT
from research_v3.analysis.figures import copy_core_figures


def main() -> None:
    source_dirs = [
        OUTPUT_ROOT / "stats_suite",
        OUTPUT_ROOT / "ablation_suite",
        OUTPUT_ROOT / "defensive_v21",
        Path("outputs") / "cicids2017_v2",
        Path("outputs") / "cicids2018_v2",
        Path("outputs") / "unsw_nb15_v2",
        Path("outputs") / "ton_iot_v2",
        Path("outputs") / "nab_v2",
    ]
    copy_core_figures(source_dirs, V3_ROOT / "paper_figures")


if __name__ == "__main__":
    main()
