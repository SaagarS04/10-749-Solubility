"""Generate the requested report automatically after data scaling completes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ensol.run_hybrid_ensemble import write_json


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/project_report"
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = output / "status.json"
    status = {"stage": "waiting_for_data_scaling", "runner_pid": os.getpid(),
              "report_path": str(root / "report/complete_experiment_report.md")}
    write_json(status_path, status)
    while True:
        dependency = json.loads((root / "artifacts/ensol_data_scaling/experiment_status.json").read_text())
        if dependency["stage"] == "complete":
            break
        time.sleep(20)
    status.update(stage="generating")
    write_json(status_path, status)
    result = subprocess.run([sys.executable, "-u", "-m", "ensol.generate_project_report"], cwd=root)
    status.update(stage="complete" if result.returncode == 0 else "failed", returncode=result.returncode)
    write_json(status_path, status)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
