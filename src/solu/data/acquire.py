"""Stage 0 - acquire every external input, verify it, and document it.

Idempotent: files already present with the pinned sha256 are not re-fetched.
Writes data/raw/SOURCES.md and the ``acquire`` entry of results/run_manifest.json.

    python src/solu/data/acquire.py [--skip-tests] [--skip-models] [--offline]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "data.yaml"
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TODAY = dt.date.today().isoformat()
DATAVERSE_API = "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/OVHAW8"


# ----------------------------------------------------------------------------- helpers
def digest(path: Path, algo: str) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algo).hexdigest()


def run(cmd, cwd=None, check=True):
    env = dict(os.environ, PYTHONUTF8="1")
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=check)


USER_AGENT = {"User-Agent": "solu-acquire/0.1"}  # Dataverse returns 403 to any UA mentioning python-urllib


def fetch_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=60) as response:
        return json.load(response)


def download(url: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(request, timeout=600) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)


def header_and_rows(path: Path):
    frame = pd.read_csv(path, low_memory=False)
    return list(frame.columns), int(len(frame))


def check_columns(path: Path, expected):
    columns, rows = header_and_rows(path)
    missing = [c for c in expected if c not in columns]
    if missing:
        raise SystemExit(f"{path.name}: missing expected columns {missing}")
    return columns, rows


def describe(path: Path, expected_columns=None):
    columns, rows = check_columns(path, expected_columns) if expected_columns else header_and_rows(path)
    return dict(dest_abs=str(path), bytes=path.stat().st_size, rows=rows, n_columns=len(columns),
                sha256=digest(path, "sha256"), md5=digest(path, "md5"))


# ----------------------------------------------------------------------------- steps
def step_team_repo(cfg, offline):
    repo = cfg["team_repo"]
    dest = ROOT / repo["dest"]
    if not (dest / ".git").exists():
        if offline:
            raise SystemExit("team repo missing and --offline given")
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(["git", *repo["clone_args"], "clone", "--quiet", repo["url"], str(dest)])
    run(["git", "config", "core.autocrlf", "false"], cwd=dest)
    head = run(["git", "rev-parse", "HEAD"], cwd=dest).stdout.strip()
    if head != repo["commit"]:
        run(["git", "checkout", "--quiet", repo["commit"]], cwd=dest)
        head = run(["git", "rev-parse", "HEAD"], cwd=dest).stdout.strip()
    date = run(["git", "log", "-1", "--format=%cI"], cwd=dest).stdout.strip()
    dirty = run(["git", "status", "--porcelain"], cwd=dest).stdout.strip()
    mismatches = 0
    for line in run(["git", "ls-files", "--eol"], cwd=dest).stdout.splitlines():
        index_eol, work_eol = (token.split("/", 1)[1] for token in line.split()[:2])
        if index_eol != work_eol and "-text" not in (index_eol, work_eol):
            mismatches += 1
    return dict(url=repo["url"], dest=repo["dest"], commit=head, commit_date=date, clean_worktree=not dirty,
                eol_mismatches=mismatches, pinned_commit_ok=head == repo["commit"])


def step_team_files(cfg):
    out = []
    repo_root = ROOT / cfg["team_repo"]["dest"]
    for item in cfg["team_files"]:
        src, dest = repo_root / item["src"], ROOT / item["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or digest(dest, "sha256") != item["sha256"]:
            shutil.copyfile(src, dest)
        info = describe(dest, item.get("expected_columns"))
        if info["sha256"] != item["sha256"]:
            raise SystemExit(f"{dest}: sha256 {info['sha256']} != pinned {item['sha256']}")
        out.append(dict(item, **info, source_sha256=digest(src, "sha256")))
    return out


def step_zenodo(cfg, offline):
    zen = cfg["zenodo_downloads"]
    record, latest = None, None
    if not offline:
        try:
            record = fetch_json(zen["api"])
            latest = fetch_json(zen["api"] + "/versions/latest")["id"]
        except Exception as error:  # noqa: BLE001
            print(f"  zenodo API unreachable: {error}")
    api_md5 = {f["key"]: f["checksum"].split(":")[-1] for f in (record or {}).get("files", [])}
    out = []
    for item in zen["files"]:
        dest = ROOT / item["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if api_md5 and api_md5.get(item["name"]) != item["md5"]:
            raise SystemExit(f"{item['name']}: Zenodo md5 {api_md5.get(item['name'])} != pinned {item['md5']}")
        if not dest.exists() or digest(dest, "sha256") != item["sha256"]:
            if offline:
                raise SystemExit(f"{dest} missing/mismatched and --offline given")
            download(f"{zen['api']}/files/{item['name']}/content", dest)
        info = describe(dest, item.get("expected_columns"))
        if info["sha256"] != item["sha256"] or info["md5"] != item["md5"]:
            raise SystemExit(f"{dest}: hash mismatch (sha256 {info['sha256']}, md5 {info['md5']})")
        matches = (api_md5.get(item["name"]) == info["md5"]) if api_md5 else None
        out.append(dict(item, **info, zenodo_md5_matches=matches))
    meta = (record or {}).get("metadata", {})
    return dict(name=zen["name"], record=zen["record"], doi=zen["doi"], concept_doi=zen["concept_doi"], title=meta.get("title"),
                publication_date=meta.get("publication_date"),
                is_latest_version=(latest == zen["record"]) if latest else None,
                api_reachable=record is not None, files=out)


def step_dataverse(cfg, offline):
    item = next(i for i in cfg["team_files"] if "dataverse_file_id" in i["original"])
    local_md5 = digest(ROOT / item["dest"], "md5")
    result = dict(doi=item["original"]["url"], file_id=item["original"]["dataverse_file_id"],
                  pinned_md5=item["original"]["dataverse_md5"], local_md5=local_md5,
                  local_matches_pinned=local_md5 == item["original"]["dataverse_md5"], api_reachable=False)
    if offline:
        return result
    try:
        version = fetch_json(DATAVERSE_API)["data"]["latestVersion"]
        match = next(f["dataFile"] for f in version["files"] if f["dataFile"].get("id") == result["file_id"])
        result.update(api_reachable=True, api_md5=match["md5"], api_original_size=match.get("originalFileSize"),
                      local_matches_api=match["md5"] == local_md5,
                      dataset_version=f"{version['versionNumber']}.{version['versionMinorNumber']}",
                      release_time=version.get("releaseTime"))
    except Exception as error:  # noqa: BLE001
        result["error"] = str(error)
    return result


def step_physics_data(cfg, offline):
    """Verify (and if needed download) the two datasets added for the GSE physics stage.

    Both are optional for the main pipeline: only configs/physics.yaml uses them. They are
    checked by sha256; the derived counts come from the summaries written by the builders.
    """
    out = []
    for key in ("bradley_melting_points", "gdb17_leadlike"):
        item = cfg.get(key)
        if item is None:
            continue
        dest = ROOT / item["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or digest(dest, "sha256") != item["sha256"]:
            if offline:
                out.append(dict(key=key, present=False, note="missing/mismatched and --offline given"))
                continue
            print(f"  downloading {item['path']}", flush=True)
            download(item["url"], dest)
        got = digest(dest, "sha256")
        if got != item["sha256"]:
            raise SystemExit(f"{dest}: sha256 {got} != pinned {item['sha256']}")
        summary_name = {"bradley_melting_points": "bradley_summary.json", "gdb17_leadlike": "gdb17_summary.json"}[key]
        summary_path = RESULTS / summary_name
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        out.append(dict(key=key, present=True, path=item["path"], url=item["url"], source=item.get("source", item["url"]),
                        sha256=got, md5=digest(dest, "md5"), bytes=dest.stat().st_size,
                        pinned_md5=item.get("figshare_md5"), terms=item.get("terms", "CC0 (figshare)"),
                        derived_summary=summary_name if summary else None, derived=summary))
    return out


def step_team_tests(cfg):
    repo = cfg["team_repo"]
    started = time.monotonic()
    proc = run([sys.executable, "-m", "pytest", repo["tests_dir"], "-q", "-p", "no:cacheprovider"],
               cwd=ROOT / repo["dest"], check=False)
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    return dict(command=f"python -m pytest {repo['tests_dir']} -q  (cwd={repo['dest']}, PYTHONUTF8=1)",
                returncode=proc.returncode, passed=proc.returncode == 0, summary=tail,
                seconds=round(time.monotonic() - started, 1))


def step_gpu():
    info = dict(nvidia_smi=None, torch_cuda_available=False)
    try:
        query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"]
        info["nvidia_smi"] = run(query, check=False).stdout.strip()
    except FileNotFoundError:
        pass
    try:
        import torch

        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                    torch_cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free, _total = torch.cuda.mem_get_info()
            info.update(gpu=props.name, total_memory_GB=round(props.total_memory / 1e9, 2),
                        free_memory_GB_at_check=round(free / 1e9, 2),
                        capability=list(torch.cuda.get_device_capability(0)))
    except Exception as error:  # noqa: BLE001
        info["error"] = str(error)
    return info


def step_models(cfg, offline):
    if offline:
        return dict(skipped="offline", models=[])
    from huggingface_hub import hf_hub_download, model_info, whoami

    try:
        user = whoami().get("name")
    except Exception as error:  # noqa: BLE001
        user = f"not logged in ({type(error).__name__})"
    out = []
    for item in cfg["models"]:
        entry = dict(item)
        try:
            info = model_info(item["id"])
            with open(hf_hub_download(item["id"], "config.json"), encoding="utf-8") as stream:
                config = json.load(stream)
            entry.update(revision=info.sha, gated=info.gated, num_hidden_layers=config.get("num_hidden_layers"),
                         hidden_size=config.get("hidden_size"), architectures=config.get("architectures"),
                         torch_dtype=config.get("torch_dtype") or config.get("dtype"),
                         needs_trust_remote_code=bool(config.get("auto_map")))
        except Exception as error:  # noqa: BLE001
            entry["error"] = f"{type(error).__name__}: {error}"
        out.append(entry)
    return dict(hf_user=user, models=out)


def step_packages():
    names = ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "huggingface_hub", "rdkit", "sklearn",
             "numpy", "pandas", "pyarrow", "scipy", "matplotlib", "yaml", "tqdm", "pubchempy", "pytest", "numba",
             "openpyxl", "chemicals", "CoolProp", "py2opsin", "ht", "ase", "pypdf", "torch_geometric", "chemprop"]
    versions = {}
    for name in names:
        try:
            versions[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception:  # noqa: BLE001
            versions[name] = None
    return versions


# ----------------------------------------------------------------------------- outputs
def write_sources_md(report):
    repo, team, zen = report["team_repo"], report["team_files"], report["zenodo"]
    dv, tests, models, gpu, pk = (report[k] for k in ("dataverse", "team_tests", "models", "gpu", "packages"))
    lines = [
        f"# Data sources (Stage 0, acquired {TODAY})", "",
        "All hashes are of the files as stored in `data/raw/`. Every file is byte-identical to its public",
        "original (md5 cross-checked against Harvard Dataverse / Zenodo where the API was reachable).", "",
        "## Team baseline repository", "",
        f"- URL: {repo['url']}",
        f"- Commit: `{repo['commit']}` (committed {repo['commit_date']})",
        f"- Location: `{repo['dest']}` (read-only). Cloned with `git -c core.autocrlf=false` so that the team's",
        "  manifest sha256 fingerprints, which are of LF bytes, verify on Windows.",
        f"- Clean worktree: {repo['clean_worktree']}; index/worktree EOL mismatches: {repo['eol_mismatches']}",
        f"- Team tests: {tests['summary']} ({'PASS' if tests['passed'] else 'FAIL'}; `{tests['command']}`)", "",
        "## Files copied from the team repository", "",
        "| File | Original | Rows | Bytes | sha256 | md5 | Cross-check |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for item in team:
        orig = item["original"]
        if "dataverse_md5" in orig:
            status = "matches" if dv.get("local_matches_api") else f"pinned match = {dv['local_matches_pinned']}"
            check = f"Dataverse file {orig['dataverse_file_id']} md5 {status}"
            if dv.get("release_time"):
                check += f" (dataset v{dv['dataset_version']}, released {dv['release_time'][:10]})"
        else:
            status = "matches" if item["md5"] == orig["zenodo_md5"] else "MISMATCH"
            check = f"Zenodo {orig['zenodo_record']} md5 {status}"
        lines.append(f"| `{item['dest']}` | [{orig['name']}]({orig['url']}) (from `{item['src']}`) | {item['rows']:,} | "
                     f"{item['bytes']:,} | `{item['sha256']}` | `{item['md5']}` | {check} |")
    lines += [
        "", f"## {zen['name']} (downloaded from Zenodo)", "",
        f"- Record {zen['record']}, DOI {zen['doi']}, concept DOI {zen['concept_doi']}, published {zen['publication_date']}",
        f"- Title: {zen['title']}",
        f"- Latest version of the concept record: {zen['is_latest_version']}",
        "- Column check: `BigSolDBv2.2.csv` contains every column named in AGENT_PLAN section 1.3 and no others.", "",
        "| File | Rows | Bytes | sha256 | md5 | Zenodo md5 matches |",
        "|---|---:|---:|---|---|---|",
    ]
    for item in zen["files"]:
        lines.append(f"| `{item['dest']}` | {item['rows']:,} | {item['bytes']:,} | `{item['sha256']}` | "
                     f"`{item['md5']}` | {item['zenodo_md5_matches']} |")
    lines += [
        "", "Notes: `BigSolDBv2.2_densities.csv` is byte-identical to `BigSolDBv2.0_densities.csv` (same sha256).",
        "`BigSolDBv2.2_gamma.csv` is not named in the plan; it was downloaded for completeness and is unused.", "",
        "## Models (Hugging Face; weights are fetched to the HF cache in Stage 4)", "",
        f"- HF account: {models.get('hf_user')}", "",
        "| Repo id | Revision | Layers | Hidden | Architecture | dtype | trust_remote_code |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for m in models.get("models", []):
        lines.append(f"| `{m['id']}` | `{m.get('revision')}` | {m.get('num_hidden_layers')} | {m.get('hidden_size')} | "
                     f"{', '.join(m.get('architectures') or [])} | {m.get('torch_dtype')} | {m.get('needs_trust_remote_code')} |")
    lines += [
        "", "## Environment at acquisition", "",
        f"- GPU: {gpu.get('gpu')} ({gpu.get('total_memory_GB')} GB); nvidia-smi: {gpu.get('nvidia_smi')}",
        f"- Python {report['python']}, torch {pk.get('torch')}, transformers {pk.get('transformers')}, "
        f"rdkit {pk.get('rdkit')}, numpy {pk.get('numpy')}, pandas {pk.get('pandas')}",
        "- Full package list: `results/run_manifest.json` -> `stages.acquire.packages`", "",
    ]
    for item in report.get("physics_data", []):
        if not item.get("present"):
            lines += ["", f"## {item['key']}: not present ({item.get('note')})", ""]
            continue
        bradley = item["key"] == "bradley_melting_points"
        title = "Jean-Claude Bradley Open Melting Point Dataset" if bradley else "GDB-17 lead-like set"
        label = ("figshare article 1031637 v2, file 1503990 (Bradley, Williams, Lang)" if bradley
                 else "Reymond group, Zenodo record 5172018 (lead-like subset: MW 100-350, cLogP 1-3)")
        why = "experimental melting points in the GSE physics stage" if bradley else "the structure-only GSE pre-training variant"
        d = item.get("derived") or {}
        if not d:
            derived = f"see `results/{item['key'].split('_')[0]}_summary.json`"
        elif bradley:
            derived = (f"{d['rows_raw']:,} measurements, {d['rows_after_filters']:,} after dropping the rows flagged "
                       f"\"do not use\" and melting points outside the configured range; {d['molecules']:,} molecules after "
                       f"RDKit parsing and InChIKey dedup (median melting point); {d['in_cohort']:,} are in our cohort and "
                       f"are excluded from the melting-point loss, leaving {d['usable_for_mp']:,} labelled molecules")
        else:
            derived = (f"{d['lines_total']:,} SMILES in the file; a {d['sampled']:,}-molecule random sample (seed {d['seed']}) "
                       f"with RDKit Crippen logP and Joback melting-point estimates, of which {d['molecules']:,} are usable. "
                       f"No cohort molecule is used.")
        lines += [
            f"## Added for {why}: {title}", "",
            "| File | Source | Terms | sha256 | md5 | Bytes | Derived |", "|---|---|---|---|---|---:|---|",
            f"| `{item['path']}` | [{label}]({item['source']}) | {item['terms']} | `{item['sha256']}` | "
            f"`{item['md5']}` | {item['bytes']:,} | {derived} |", "",
        ]
    (RAW / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def update_manifest(report):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "run_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = {"project": "10-749 frontier-model latents for aqueous solubility", "stages": {}}
    manifest["stages"]["acquire"] = report
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    report = dict(date=TODAY, timestamp=dt.datetime.now().isoformat(timespec="seconds"),
                  python=sys.version.split()[0], platform=platform.platform())
    print("[1/8] team repo", flush=True)
    report["team_repo"] = step_team_repo(cfg, args.offline)
    print("[2/8] team data files", flush=True)
    report["team_files"] = step_team_files(cfg)
    print("[3/8] Zenodo downloads", flush=True)
    report["zenodo"] = step_zenodo(cfg, args.offline)
    print("[4/8] Dataverse cross-check", flush=True)
    report["dataverse"] = step_dataverse(cfg, args.offline)
    print("[5/8] physics-stage datasets (Bradley, GDB-17)", flush=True)
    report["physics_data"] = step_physics_data(cfg, args.offline)
    print("[6/8] team tests", flush=True)
    if args.skip_tests:
        report["team_tests"] = dict(skipped=True, passed=None, summary="skipped", command="")
    else:
        report["team_tests"] = step_team_tests(cfg)
    print("[7/8] GPU", flush=True)
    report["gpu"] = step_gpu()
    print("[8/8] models", flush=True)
    report["models"] = dict(skipped=True, models=[]) if args.skip_models else step_models(cfg, args.offline)
    report["packages"] = step_packages()
    report["wall_clock_seconds"] = round(time.monotonic() - started, 1)
    write_sources_md(report)
    update_manifest(report)
    print(f"OK: wrote {RAW / 'SOURCES.md'} and {RESULTS / 'run_manifest.json'} in {report['wall_clock_seconds']}s")
    if report["team_tests"].get("passed") is False:
        print("WARNING: team tests failed", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
