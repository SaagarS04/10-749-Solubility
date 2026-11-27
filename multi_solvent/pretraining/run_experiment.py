"""Resume pretraining, then run the three authorized downstream seeds."""
from pathlib import Path
import json
import subprocess
import sys
from datetime import datetime, timezone


def main():
    root = Path(__file__).resolve().parents[1]
    status_path = root / "artifacts/pretraining/experiment_status.json"
    python = sys.executable
    commands = [
        ("pretraining", [python, "-u", "-m", "pretraining.train", "--batch-size", "512",
                         "--num-workers", "4", "--cpu-threads", "6", "--epochs", "5"]),
    ]
    for seed in (42, 43, 44):
        commands.append((f"finetuning_seed_{seed}", [
            python, "-u", "-m", "ensol.train", "--pretrained-solute",
            "artifacts/pretraining/ensol_solute_pretrained.pt", "--output-dir",
            "artifacts/ensol_pretrained", "--seed", str(seed), "--device", "cpu",
            "--cpu-threads", "6",
        ]))
    commands.append(("aggregate", [python, "-m", "ensol.summarize", "--output-dir",
                                   "artifacts/ensol_pretrained"]))
    for stage, command in commands:
        status = {"stage": stage, "state": "running", "updated_utc": datetime.now(timezone.utc).isoformat()}
        status_path.write_text(json.dumps(status, indent=2))
        print(f"\nStarting {stage}", flush=True)
        result = subprocess.run(command, cwd=root)
        if result.returncode:
            status.update(state="failed", returncode=result.returncode)
            status_path.write_text(json.dumps(status, indent=2))
            sys.exit(result.returncode)
    status_path.write_text(json.dumps({"state": "complete", "updated_utc": datetime.now(timezone.utc).isoformat()}, indent=2))


if __name__ == "__main__":
    main()
