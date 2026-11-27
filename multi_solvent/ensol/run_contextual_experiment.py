"""Run one development seed; expand only if validation Spearman improves."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/ensol_contextual"
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "experiment_status.json"
    baseline = json.loads((root / "artifacts/ensol/ensol_seed_42_metrics.json").read_text())
    threshold = baseline["validation"]["spearman_r"]
    for seed in (42, 43, 44):
        status_path.write_text(json.dumps({"state": "running", "seed": seed}, indent=2))
        command = [sys.executable, "-u", "-m", "ensol.train", "--interaction-order", "contextual",
                   "--output-dir", str(output), "--seed", str(seed), "--device", "cpu", "--cpu-threads", "6"]
        result = subprocess.run(command, cwd=root)
        if result.returncode:
            status_path.write_text(json.dumps({"state": "failed", "seed": seed, "returncode": result.returncode}))
            sys.exit(result.returncode)
        metrics = json.loads((output / f"ensol_seed_{seed}_metrics.json").read_text())
        if seed == 42 and metrics["validation"]["spearman_r"] <= threshold:
            status_path.write_text(json.dumps({"state": "complete", "decision": "pilot did not improve validation; additional seeds not run",
                "baseline_validation_spearman": threshold,
                "pilot_validation_spearman": metrics["validation"]["spearman_r"]}, indent=2))
            return
    subprocess.run([sys.executable, "-m", "ensol.summarize", "--output-dir", str(output)], cwd=root, check=True)
    status_path.write_text(json.dumps({"state": "complete", "decision": "three seeds completed"}, indent=2))


if __name__ == "__main__":
    main()
