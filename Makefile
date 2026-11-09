# 10-749 project pipeline. Run from the repo root. On Windows without GNU make,
# use:  python make.py <target>   (same targets).
PY ?= python
export PYTHONUTF8 = 1

.PHONY: all acquire data splits baselines extract probes lora analysis figures report test

all: acquire data splits baselines extract probes lora analysis figures report

acquire:
	$(PY) src/solu/data/acquire.py

data:
	$(PY) src/solu/data/build_cohort.py
	$(PY) src/solu/data/noise_floor.py

splits:
	$(PY) src/solu/splits/make_splits.py

baselines extract probes lora analysis figures report:
	@echo "target '$@' is implemented in a later stage (see PROGRESS.md)"; exit 1

test:
	$(PY) -m pytest tests/ -q
