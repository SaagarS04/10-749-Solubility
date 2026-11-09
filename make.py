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
