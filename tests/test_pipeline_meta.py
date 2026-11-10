"""The Makefile and make.py must stay in step, and the physics-stage downloads must be hash-checked.

make.py exists because the team's Windows machine has no GNU make. Two copies of the pipeline
drift silently, so this test compares them command by command.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solu.data import acquire  # noqa: E402


def makefile_targets():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets, current = {}, None
    for line in text.splitlines():
        if line.startswith("\t"):
            if current and line.strip():
                targets[current].append(line.strip())
        elif re.match(r"^[a-z][a-z0-9_]*:", line) and not line.startswith(".PHONY"):
            current = line.split(":")[0]
            targets.setdefault(current, [])
    return targets


def load_make_py():
    """Import make.py by path: it sits at the repo root, not inside the package."""
    spec = importlib.util.spec_from_file_location("project_make", ROOT / "make.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_py_targets():
    return {name: [" ".join(["$(PY)"] + list(cmd[1:])) for cmd in cmds]
            for name, cmds in load_make_py().TARGETS.items()}


def test_makefile_and_make_py_list_the_same_commands():
    mk, py = makefile_targets(), make_py_targets()
    mk.pop("all", None)
    assert set(mk) == set(py), f"targets differ: Makefile-only {set(mk) - set(py)}, make.py-only {set(py) - set(mk)}"
    for name in sorted(mk):
        assert mk[name] == py[name], f"target {name} differs: Makefile {mk[name]} vs make.py {py[name]}"


def test_all_target_covers_every_stage_in_order():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    all_line = next(line for line in text.splitlines() if line.startswith("all:"))
    assert all_line.split(":", 1)[1].split() == load_make_py().ORDER


def test_physics_datasets_are_pinned_by_sha256_in_data_yaml():
    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    for key in ("bradley_melting_points", "gdb17_leadlike"):
        entry = cfg[key]
        assert len(entry["sha256"]) == 64 and entry["url"].startswith("https://")


def test_step_physics_data_rejects_a_corrupted_file(tmp_path, monkeypatch):
    data = tmp_path / "raw" / "thing.txt"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"the real file")
    good = acquire.digest(data, "sha256")
    cfg = {"bradley_melting_points": {"path": "raw/thing.txt", "url": "https://example.invalid/x", "sha256": good}}
    monkeypatch.setattr(acquire, "ROOT", tmp_path)
    monkeypatch.setattr(acquire, "RESULTS", tmp_path / "results")
    (tmp_path / "results").mkdir()
    assert acquire.step_physics_data(cfg, offline=True)[0]["sha256"] == good

    data.write_bytes(b"tampered")
    out = acquire.step_physics_data(cfg, offline=True)
    assert out[0]["present"] is False and "offline" in out[0]["note"]

    # not offline it re-downloads, and a download that still mismatches must fail loudly
    monkeypatch.setattr(acquire, "download", lambda url, dest: dest.write_bytes(b"still wrong"))
    with pytest.raises(SystemExit):
        acquire.step_physics_data(cfg, offline=False)


def test_sources_md_documents_the_physics_datasets():
    text = (ROOT / "data" / "raw" / "SOURCES.md").read_text(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    for key in ("bradley_melting_points", "gdb17_leadlike"):
        assert cfg[key]["sha256"] in text, f"{key} sha256 missing from SOURCES.md"
    manifest = json.loads((ROOT / "results" / "run_manifest.json").read_text(encoding="utf-8"))
    recorded = {item["key"] for item in manifest["stages"]["acquire"].get("physics_data", [])}
    assert recorded == {"bradley_melting_points", "gdb17_leadlike"}
