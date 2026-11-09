"""Windows fallback for the Makefile: ``python make.py <target> [<target> ...]``.

Targets mirror the Makefile exactly. GNU make is not installed on the team's
Windows machine; this keeps "one command per stage" true there.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

TARGETS = {
    "acquire": [[PY, "src/solu/data/acquire.py"]],
    "data": [[PY, "src/solu/data/build_cohort.py"], [PY, "src/solu/data/noise_floor.py"]],
    "splits": [[PY, "src/solu/splits/make_splits.py"]],
    "baselines": [[PY, "src/solu/baselines/gc_pfdsim.py", "--version", "v20", "--splits", "random", "--gate"],
                  [PY, "src/solu/baselines/mean.py"], [PY, "src/solu/baselines/esol.py"],
                  [PY, "src/solu/baselines/gc_pfdsim.py"], [PY, "src/solu/baselines/fingerprints.py"],
                  [PY, "src/solu/baselines/gnn.py"], [PY, "src/solu/baselines/chemprop_runner.py"]],
    "extract": [[PY, "src/solu/latents/extract_qwen.py", "--all"], [PY, "src/solu/latents/extract_molformer.py", "--both"]],
    "probes": [[PY, "src/solu/probes/run_probes.py", "--all"]],
    "lora": [[PY, "src/solu/lora/train_lora.py"]],
    "analysis": [[PY, "src/solu/analysis/learning_curves.py"], [PY, "src/solu/analysis/aggregate.py"]],
    "figures": [[PY, "src/solu/figures/make_figures.py"]],
    "report": [[PY, "src/solu/report/fill_numbers.py"], [PY, "src/solu/report/build.py"]],
    "test": [[PY, "-m", "pytest", "tests/", "-q"]],
    # Later stages are added as they are implemented (see PROGRESS.md).
}
ORDER = ["acquire", "data", "splits", "baselines", "extract", "probes", "lora", "analysis", "figures", "report"]


def main(argv):
    targets = argv or ["all"]
    if targets == ["all"]:
        targets = ORDER
    env = dict(os.environ, PYTHONUTF8="1")
    for target in targets:
        if target not in TARGETS:
            sys.exit(f"target '{target}' is implemented in a later stage (see PROGRESS.md)")
        for cmd in TARGETS[target]:
            print("+", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
