from __future__ import annotations

from pathlib import Path

import pandas as pd


def copy_core_figures(source_dirs: list[Path], paper_figures: Path) -> None:
    paper_figures.mkdir(parents=True, exist_ok=True)
    for src in source_dirs:
        for name in ["roc_clean_vs_attack.png", "cost_vs_evasion.png", "attack_tradeoff_scatter.png", "critical_difference_diagram.png", "simple_vs_deep_exploitability.png", "importance_entropy_vs_attack_success.png", "ci_errorbar_plots.png", "v21_vs_v2_summary.png"]:
            path = src / name
            if path.exists():
                (paper_figures / f"{src.name}_{name}").write_bytes(path.read_bytes())


def export_tables(tables: dict[str, pd.DataFrame], paper_tables: Path) -> None:
    paper_tables.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(paper_tables / f"{name}.csv", index=False)
