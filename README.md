# Frontier-model latents for aqueous solubility (CMU 10-749, Fall 2026)

Layer-wise probing and LoRA adaptation of Qwen3 (0.6B/1.7B/4B) and MolFormer-XL for aqueous `logS`, against
group-contribution, ESOL, fingerprint and graph baselines on random, scaffold and size splits. The specification is
[AGENT_PLAN.MD](AGENT_PLAN.MD); the running log with every decision, gate and deviation is [PROGRESS.md](PROGRESS.md).

## Setup

* Windows 11, Python 3.11 (user-site packages), one NVIDIA RTX 5070 Ti (16 GB), CUDA 12.8. Linux should work unchanged.
* `pip install -r requirements.txt` (versions pinned to what produced the results).
* Hugging Face login (`huggingface_hub` token) for `Qwen/Qwen3-*` and `ibm-research/MoLFormer-XL-both-10pct` (all public).
* **Always run Python in UTF-8 mode** (`PYTHONUTF8=1`): the team's baseline code opens CSVs with the locale codec.
  `make.py`, the `Makefile` and every entry script set or enforce this.
* For the report: MiKTeX (with auto-install) and Strawberry Perl (for `latexmk`), both installable via `winget`.

## Reproduce

```
python make.py all            # Windows without GNU make
make all                      # Linux/macOS
```
Stages (each is one command; `python make.py <target>`):

| target | what | runtime here |
|---|---|---|
| `acquire` | clone `pfdsim/pfdsim` (pinned commit, LF line endings), copy AqSolDB + BigSolDB v2.0, download BigSolDB v2.2 from Zenodo, verify every hash, run the team's tests, check GPU/HF; writes `data/raw/SOURCES.md` | 20 s |
| `data` | cohort via the team's `prepare_water` + domain rule (**gate: v2.0 = 9,044**), names, noise floor | 20 s |
| `splits` | random (team scheme, **gate: equals the team's folds**), scaffold, size; `results/split_stats.csv` | 1 s |
| `baselines` | GC wrapper (**gate: MAE 0.835 / 1.024 reproduced to 1e-12**), mean, ESOL, ECFP ridge, GINE grid + runs, Chemprop | CPU 5 min; GPU ~2 h |
| `extract` | per-layer pooled latents for 8 representations → `latents/` (7.8 GB) | 4 GPU-min |
| `probes` | ridge at every layer/split/fold, MLP probes, control task, `best_layers.json` | see PROGRESS.md |
| `lora` | LoRA r∈{4,16} + head-only at the best layer of the chosen encoder | see PROGRESS.md |
| `analysis` | learning curves, hypothesis tests, tables → `results/summary.json` | see PROGRESS.md |
| `figures` | F1–F8 (PDF + PNG) | 1 min |
| `report` | `report/numbers.tex` from `summary.json`, `latexmk`, 8-page check | 1 min |
| `test` | `pytest tests/` | 30 s |

## Where things are

* `configs/*.yaml` – every hyperparameter and pinned hash. `splits/*.json` – InChIKey lists per fold (train/val/test).
* `results/preds/{model}_{split}_fold{k}_seed{s}.csv` – per-molecule predictions; **all metrics are recomputed from these**.
* `results/summary.json` – the single source for the report; `results/run_manifest.json` – versions, GPU, times, gates.
* `results/FAILURES.md` – anything that failed or was skipped. `data/raw/SOURCES.md` – provenance of every input.
* `external/pfdsim/` – the team's repository at commit `cc6b9c6a`, read-only.

## Known deviations from the plan

See the "Deviations" items in [PROGRESS.md](PROGRESS.md). In short: the test bound on labels was widened to −13.5 for
one AqSolDB molecule; the team's Nannoolal studies used an uncommitted `nannoolal_method.py`, but the committed version
reproduces their predictions exactly; `git` on Windows must not convert line endings (handled by `acquire.py`).
