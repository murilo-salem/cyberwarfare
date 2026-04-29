from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .common import ROOT, V3_ROOT


def build_repro_pack() -> None:
    freeze = subprocess.check_output([str(ROOT / ".venv" / "bin" / "pip"), "freeze"], text=True)
    (V3_ROOT / "requirements.txt").write_text(freeze, encoding="utf-8")
    environment = {
        "name": "cyberwarfare-v3",
        "channels": ["defaults"],
        "dependencies": [
            "python=3.12",
            "pip",
            {"pip": freeze.strip().splitlines()},
        ],
    }
    import yaml

    (V3_ROOT / "environment.yml").write_text(yaml.safe_dump(environment, sort_keys=False), encoding="utf-8")
    dataset_hashes = {}
    for manifest in (ROOT / "data" / "raw").glob("*/manifest.json"):
        dataset_hashes[manifest.parent.name] = json.loads(manifest.read_text())
    commit_hash = "unavailable_not_a_git_repo"
    content = f"""# Reproducibility

## Environment

- Python: 3.12
- Commit hash: {commit_hash}
- Virtualenv: `.venv`

## Datasets

Dataset manifests are recorded below.

```json
{json.dumps(dataset_hashes, indent=2)}
```

## Reproduction commands

```bash
.venv/bin/python research_v3/experiments/run_full_suite.py
.venv/bin/python research_v3/experiments/run_ablation_suite.py
.venv/bin/python research_v3/experiments/run_stats_suite.py
.venv/bin/python research_v3/experiments/run_defensive_v21.py
.venv/bin/python research_v3/experiments/reproduce_paper_tables.py
.venv/bin/python research_v3/experiments/reproduce_paper_figures.py
```
"""
    (V3_ROOT / "REPRODUCIBILITY.md").write_text(content, encoding="utf-8")
