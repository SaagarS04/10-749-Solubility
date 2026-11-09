"""Import the team's pfdsim/solubility modules without modifying anything under external/.

The team's scripts open CSVs with the locale default codec, so the interpreter must run in
UTF-8 mode on Windows. ``ensure_utf8_mode()`` re-executes the current script under
``PYTHONUTF8=1`` if that is not already the case.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PFDSIM = ROOT / "external" / "pfdsim"
SOLUBILITY = PFDSIM / "solubility"
TEAM_RESULTS = SOLUBILITY / "results"
TEAM_DATA = SOLUBILITY / "data"


def ensure_utf8_mode():
    if sys.flags.utf8_mode:
        return
    env = dict(os.environ, PYTHONUTF8="1")
    completed = subprocess.run([sys.executable, *sys.argv], env=env)
    sys.exit(completed.returncode)


def add_team_paths():
    for path in (str(SOLUBILITY), str(PFDSIM)):
        if path not in sys.path:
            sys.path.insert(0, path)


def team_module(name: str):
    """Import e.g. ``team_module('benchmark_aqueous_count_regression')``."""
    add_team_paths()
    from rdkit import rdBase

    rdBase.DisableLog("rdApp.*")
    return importlib.import_module(name)


def team_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PFDSIM, text=True, capture_output=True, check=True).stdout.strip()
