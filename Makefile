# 10-749 project pipeline. Run from the repo root. On Windows without GNU make,
# use:  python make.py <target>   (same targets).
PY ?= python
export PYTHONUTF8 = 1

.PHONY: all acquire data splits baselines extract probes lora physdata physics analysis figures report test

all: acquire data splits baselines extract probes lora physdata physics analysis figures report

acquire:
	$(PY) src/solu/data/acquire.py

data:
	$(PY) src/solu/data/build_cohort.py
	$(PY) src/solu/data/noise_floor.py

splits:
	$(PY) src/solu/splits/make_splits.py

baselines:
	$(PY) src/solu/baselines/gc_pfdsim.py --version v20 --splits random --gate
	$(PY) src/solu/baselines/mean.py
	$(PY) src/solu/baselines/esol.py
	$(PY) src/solu/baselines/gc_pfdsim.py
	$(PY) src/solu/baselines/fingerprints.py
	$(PY) src/solu/baselines/gnn.py
	$(PY) src/solu/baselines/chemprop_runner.py

extract:
	$(PY) src/solu/latents/extract_qwen.py --all
	$(PY) src/solu/latents/extract_molformer.py --both

probes:
	$(PY) src/solu/probes/run_probes.py --all

lora:
	$(PY) src/solu/lora/train_lora.py
	$(PY) src/solu/lora/train_lora.py --encoder molformer_smiles

# Post-hoc team additions: physics-informed (GSE) pre-training. physdata builds the two
# interim tables; physics runs the three variants and everything that reads their adapters.
physdata:
	$(PY) src/solu/data/bradley.py
	$(PY) src/solu/data/gdb17.py

physics:
	$(PY) src/solu/lora/physics_pretrain.py --variant bradley
	$(PY) src/solu/probes/run_probes.py --latents molformer-gse_smiles --probe all
	$(PY) src/solu/lora/train_lora.py --encoder molformer_smiles --ranks 16 --init-adapters results/physics_adapters --label-suffix _molformer_gse
	$(PY) src/solu/lora/physics_pretrain.py --variant gdb17_gse
	$(PY) src/solu/probes/run_probes.py --latents molformer-gdb_smiles --probe all
	$(PY) src/solu/lora/train_lora.py --encoder molformer_smiles --ranks 16 --init-adapters results/physics_adapters_gdb --label-suffix _molformer_gdb
	$(PY) src/solu/lora/physics_pretrain.py --variant gdb17_logp
	$(PY) src/solu/probes/run_probes.py --latents molformer-gdblogp_smiles --probe all

analysis:
	$(PY) src/solu/analysis/learning_curves.py
	$(PY) src/solu/analysis/aggregate.py

figures:
	$(PY) src/solu/figures/make_figures.py

report:
	$(PY) src/solu/report/fill_numbers.py
	$(PY) src/solu/report/build.py

test:
	$(PY) -m pytest tests/ -q
