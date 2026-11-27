"""Preserve original runs and resume all three epoch-10 models to epoch 30."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_long"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "experiment_status.json"
    sources = [("original", Path("artifacts/ensol"), []),
               ("sandwich", Path("artifacts/ensol_stacked/sandwich"), ["--stacked-order", "sandwich"]),
               ("early", Path("artifacts/ensol_stacked/early"), ["--stacked-order", "early"])]
    for name, source, _ in sources:
        destination = output / name
        destination.mkdir(exist_ok=True)
        for suffix in ("latest.pt", "best.pt", "history.json"):
            target = destination / f"ensol_seed_42_{suffix}"
            if not target.exists(): shutil.copy2(source / target.name, target)
    comparison = {}
    for name, source, extra in sources:
        status.write_text(json.dumps({"stage": "training", "variant": name, "target_epoch": 30}))
        print(f"Starting extended {name}: resume epoch 10, target epoch 30", flush=True)
        command = [sys.executable, "-u", "-m", "ensol.train", "--output-dir", str(output / name),
            "--epochs", "30", "--seed", "42", "--device", "cpu", "--cpu-threads", "6",
            "--log-training-evaluation", *extra]
        process = subprocess.Popen(command, cwd=root)
        last_modified = None
        while process.poll() is None:
            history = output / name / "ensol_seed_42_history.json"
            modified = history.stat().st_mtime_ns if history.exists() else None
            if modified != last_modified:
                subprocess.run([sys.executable, "-m", "ensol.plot_long_curves"], cwd=root)
                last_modified = modified
            time.sleep(20)
        if process.returncode:
            status.write_text(json.dumps({"stage": "failed", "variant": name, "returncode": process.returncode}))
            raise SystemExit(process.returncode)
        comparison[name] = json.loads((output / name / "ensol_seed_42_metrics.json").read_text())
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2))
    subprocess.run([sys.executable, "-m", "ensol.plot_long_curves"], cwd=root, check=True)
    status.write_text(json.dumps({"stage": "complete", "target_epoch": 30}, indent=2))


if __name__ == "__main__": main()
