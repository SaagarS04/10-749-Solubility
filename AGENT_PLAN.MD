# AGENT_PLAN.md — 10-749 Final Project: Frontier-Model Latents for Aqueous Solubility

**Team:** Anthony Xu, Michael Liang, Saagar Shah (CMU 10-749, Fall 2026)
**Hard deadlines:** final presentation in the last week of class (slides due before it); final report **Dec 11, 2026** (≤ 8 pages NeurIPS format, excluding references).
**Your job (Claude Code agent):** build the full pipeline end to end, run every experiment below, produce all results, figures and tables, and write a complete draft of the final report whose every number is generated from saved results. Work autonomously, but obey the guardrails in §0.

---

## 0. Operating rules (read first, follow always)

1. **Never fabricate.** Every number, figure and claim in the report must come from a file in `results/` produced by code in this repo. If an experiment fails or is skipped, say so in the report and in `results/FAILURES.md`. Never invent a result, citation, dataset statistic or hyperparameter that was not used.
2. **Hypotheses are tested, not confirmed.** §4 pre-registers each hypothesis with a decision rule. Report whatever the data says, including null and negative results. Do not change decision rules after seeing results; if you think a rule is wrong, log the issue in `PROGRESS.md` and report both.
3. **No leakage.** Splits are computed once, saved to disk, and reused by every model. Unit tests (§9) must assert no molecule (InChIKey) overlap and no scaffold overlap across train/test where required. All preprocessing (scalers, PCA, hyperparameter selection) is fit on the training fold only.
4. **Reproducibility.** Config-driven (`configs/*.yaml`), fixed seeds, one command per stage, and `make all` reproduces everything from raw data. Log package versions, GPU type and wall-clock time per stage to `results/run_manifest.json`.
5. **Progress log.** Keep `PROGRESS.md` updated after every stage: what ran, what it produced, anything surprising, open issues. This is how the team reviews your work.
6. **Stop and ask** (write the question at the top of `PROGRESS.md` and continue with everything not blocked) when: a required input in §1.3 is missing; a decision would change the scientific question; GPU memory or time makes a planned experiment infeasible (propose the fallback in §8 first).
7. **Citations.** Only cite works listed in §11 or ones you have verified exist (title, authors, venue, year). Mark anything unverified `% TODO VERIFY` in the `.bib`.
8. **Budget.** Target ≤ ~25 GPU-hours total on **one 16 GB GPU**. Never load a model whose bf16 weights exceed ~10 GB (no Qwen3-8B; no 4-bit quantized extraction, because quantization distorts hidden states). Check `torch.cuda.max_memory_allocated()` on a small batch before every full run. Probes are CPU-cheap; LoRA is the most expensive stage.

---

## 1. Project definition

### 1.1 Central question
Do latent states of frontier models encode **experimentally measured aqueous solubility**; at which layer; and does that reflect **molecular structure** or **memorized facts**? We extract hidden states from (a) **Qwen3-4B**, a general open-weight LLM (the same model arXiv 2606.03057 probes, so results are comparable), plus Qwen3-0.6B and Qwen3-1.7B for a model-size sweep, and (b) **MolFormer-XL**, a chemistry SMILES encoder. We train probes from each layer to log solubility, LoRA-fine-tune the better of Qwen3-4B and MolFormer, and compare against classical group-contribution (GC), ESOL, fingerprint and Chemprop baselines on random, scaffold and size-stratified splits.

### 1.2 Task
- **Input:** a neutral, single-fragment, carbon-containing organic molecule (SMILES; for one arm, its name).
- **Output:** `logS` = log10 of aqueous solubility in mol/L at 20–30 °C.
- **Scope:** water only. Organic solvents appear only in the optional UNIFAC transfer stretch (evaluation only, no training).
- GDB-17 pretraining from the midway report is **dropped** (professor recommended frontier-model latents). The report must explain this change.

### 1.3 Inputs you acquire yourself (Stage 0) — only GPU and HF login come from the team
You source and download everything. Record every download (URL, record/commit id, date, SHA-256, size) in `data/raw/SOURCES.md` and `results/run_manifest.json`. Stop and ask only if a download is impossible (e.g. no network).

| Item | Where to get it | Put it at |
|---|---|---|
| **Team baseline repo** (`pfdsim/pfdsim`, folder `solubility/`) | `git clone https://github.com/pfdsim/pfdsim.git external/pfdsim`, then record the exact commit SHA. Clone the **whole repo**: the study imports shared modules from the repo root (`unifac.py`, `unifac_fragmenter.py`, `nannoolal_method.py`, `compiled_unifac.py`, …) and parameter tables in `data/`. Do **not** modify anything under `external/`; wrap it (Stage 3) | `external/pfdsim/` |
| **AqSolDB** (curated) | Already in the team repo as `external/pfdsim/solubility/data/curated-solubility-dataset.csv` (AqSolDB format: ID, Name, InChI, InChIKey, SMILES, Solubility, …). Cross-check its row count and hash against the original on Harvard Dataverse (doi:10.7910/DVN/OVHAW8) if reachable, and note the result | `data/raw/aqsoldb.csv` (copy) |
| **BigSolDB v2.0** (the version the team's baselines used) | Already in the team repo: `external/pfdsim/solubility/data/BigSolDBv2.0.csv` (+ `_densities.csv`). Original: Zenodo record 15094979 | `data/raw/BigSolDBv2.0.csv` (copy) |
| **BigSolDB v2.2** (the version the midway report names) | Zenodo record **22648301** (DOI 10.5281/zenodo.22648301), file `BigSolDBv2.2.csv` (plus `_densities`, `_methods`, `_solid_forms`). Verify on Zenodo that this is the latest version and the columns match: SMILES_Solute, Temperature_K, Solvent, SMILES_Solvent, Solubility(mole_fraction), Solubility(mol/L), LogS(mol/L), LogS(mole_fraction), Compound_Name, CAS, PubChem_CID, FDA_Approved, Source, solid_form_label | `data/raw/BigSolDBv2.2*.csv` |
| GPU (16 GB) and Hugging Face login | Team provides | — |
| Models: `Qwen/Qwen3-4B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-0.6B`, MolFormer-XL | Hugging Face. Record revision hashes. The MolFormer repo id is `ibm-research/MoLFormer-XL-both-10pct` (older alias `ibm/MoLFormer-XL-both-10pct`) and requires `trust_remote_code=True`; verify which id resolves | HF cache |

**Dataset version decision (pre-set; the team may override):** first reproduce the team's results on **v2.0** (cohort of 9,044 molecules; expanded-Nannoolal adaptive MAE 0.835 on 8,128 valid molecules) as a pipeline check. Then run all main experiments on **v2.2** with the identical label rules, because that is the version the midway report cites. Report both cohort sizes. If v2.2 changes the cohort by > 15% or breaks the team's code, run the main experiments on v2.0 instead and say why.

---

## 2. Repository layout

```
.
├── AGENT_PLAN.md            # this file
├── PROGRESS.md              # running log (you maintain)
├── README.md                # how to reproduce (you write, §10)
├── Makefile                 # make acquire | data | splits | baselines | extract | probes | lora | analysis | figures | report | all
├── environment.yml / requirements.txt
├── configs/
│   ├── data.yaml  splits.yaml  baselines.yaml  extract.yaml  probes.yaml  lora.yaml  figures.yaml
├── external/pfdsim/         # team baseline repo, cloned in Stage 0, read-only
├── src/solu/
│   ├── data/      acquire.py  build_cohort.py  names.py  noise_floor.py
│   ├── splits/    make_splits.py
│   ├── baselines/ mean.py  esol.py  gc_pfdsim.py  fingerprints.py  graphs.py  gnn.py  chemprop_runner.py
│   ├── latents/   extract_qwen.py  extract_molformer.py  pooling.py
│   ├── probes/    run_probes.py  controls.py
│   ├── lora/      train_lora.py  model.py
│   ├── analysis/  metrics.py  stats.py  learning_curves.py  size_analysis.py  coverage.py  aggregate.py
│   ├── figures/   make_figures.py
│   └── report/    fill_numbers.py
├── tests/           test_splits.py  test_cohort.py  test_metrics.py  test_pooling.py
├── data/            raw/  interim/  processed/   (processed/cohort.parquet is the single source of truth)
├── splits/          random.json  scaffold.json  size.json
├── latents/         {model}_{input}/layer_{k}.npy  (fp16, gitignored)
├── results/         *.csv  *.json  run_manifest.json  FAILURES.md
├── figures/         *.pdf  *.png
├── report/          main.tex  neurips_2025.sty  refs.bib  numbers.tex  sections/*.tex
└── slides/          outline.md
```

---

## 3. Environment

Python 3.11. Pin versions in `requirements.txt` after confirming they install:
`torch` (CUDA build matching the GPU), `torch_geometric` (matching the torch/CUDA build), `transformers` (version supporting Qwen3), `peft`, `accelerate`, `bitsandbytes` (only for the QLoRA fallback), `rdkit`, `chemprop` (v2.x), plus the team repo's own dependencies (`numba`, `openpyxl`; see `external/pfdsim/pyproject.toml` / `uv.lock`), `scikit-learn`, `numpy`, `pandas`, `pyarrow`, `scipy`, `matplotlib`, `seaborn` (optional), `pyyaml`, `tqdm`, `pubchempy` (name lookup), `pytest`.
Record exact installed versions in `results/run_manifest.json`.

---

## 4. Pre-registered hypotheses and decision rules

Primary metric: **MAE in log10 units**, averaged over test folds. "Fold std" = std of per-fold MAE. Comparisons are **paired** (same folds, same molecules).

| ID | Hypothesis | Test | Supported if | Refuted / null if |
|---|---|---|---|---|
| **H1** | Solubility is best decoded from intermediate layers, not the final layer, in both models | Ridge probe at every layer, scaffold split | Best layer is not the last, and best-layer MAE < last-layer MAE by more than 1 fold std, for both models | Last layer is best or within 1 fold std |
| **H2** | MolFormer (SMILES) beats Qwen3-4B (SMILES); Qwen3-4B (name) closes much of that gap | Best-layer ridge probes on the name-available subset, scaffold split | MAE(MolFormer) < MAE(Qwen3-4B-SMILES), and MAE(Qwen3-4B-name) < MAE(Qwen3-4B-SMILES), each with paired Wilcoxon p < 0.05 on per-molecule absolute errors | Otherwise; report the actual ordering |
| **H3** | Frozen latents degrade less than GC and the from-scratch graph models from random to scaffold split | Δ = MAE(scaffold) − MAE(random) per model | Δ for the best frozen-latent probe < Δ for GC, our PyG GNN and Chemprop, with non-overlapping fold-bootstrap 95% CIs | Otherwise |
| **H4** | Frontier latents help most at low label counts | Learning curves, scaffold split, fractions {1, 5, 10, 25, 50, 100}% | Gap (GC MAE − best latent MAE) is larger at ≤ 10% than at 100% | Gap constant or reversed |
| **H5** | Solubility decodability improves with LLM size | Best-layer ridge MAE (scaffold) for Qwen3-0.6B, 1.7B and 4B, SMILES input | MAE decreases monotonically with size, and 4B vs 0.6B differ by more than 1 fold std | Flat or non-monotonic; report as is |

**Interpretation aids (required, not hypotheses):**
- **Random-weights control:** probe a randomly initialized MolFormer (same architecture, `from_config`) at every layer. Latent structure that beats this control is attributable to pretraining.
- **Control task (Hewitt & Liang 2019):** fit the same probes to labels permuted within the training fold; report the probe's "selectivity" (real MAE vs permuted MAE).
- **Noise floor:** aleatoric error estimated from cross-source duplicate measurements (§5.1). Report how far each model is above it.
- **Leakage note:** AqSolDB is public and probably in LLM pretraining data. H2 (name vs SMILES) and the scaffold split serve as memorization controls. Additionally report Qwen3-4B-name performance separately on AqSolDB-sourced vs BigSolDB-only molecules.

---

## 5. Stages (in order)

### Stage 0 — Acquire (`make acquire`)
`acquire.py` performs every download in §1.3, verifies hashes and columns, and writes `data/raw/SOURCES.md`. Then run the team's tests (`python -m pytest external/pfdsim/solubility/tests/`, from inside `external/pfdsim`) and record pass/fail. Read `external/pfdsim/solubility/README.md`, `METRICS_SUMMARY.md` and `MAE_SUMMARY.md` before Stage 1; they define the team's label rules, filters, fold scheme and validity screen.

### Stage 1 — Cohort (`make data`)
**5.1 Build `data/processed/cohort.parquet` with the team's exact rules.** Do not re-implement the labels independently, or comparisons with the midway break. Import from `external/pfdsim/solubility/`:
1. `benchmark_aqueous_count_regression.prepare_water(data_dir)`. It reads `curated-solubility-dataset.csv` (AqSolDB) and `BigSolDBv2.0.csv`; keeps BigSolDB water rows at 293.15–303.15 K using `LogS(mol/L)`; takes the median per (molecule, source, temperature), then the temperatures nearest 298.15 K per source, then the median across sources; **AqSolDB's curated value takes priority** on overlapping molecules. It returns rows with `inchi` key, `smiles`, `name`, `source` (AqSolDB / BigSolDB_only), `logS_mol_L`, `AqSolDB_logS`, `BigSolDB_logS`, `neutral_single`, plus an audit dict.
2. For v2.2, call the same function on a temporary data directory where `BigSolDBv2.0.csv` is a copy of `BigSolDBv2.2.csv` (the column names it reads exist in both). Don't edit the team's code.
3. Apply the team's molecular domain: **neutral, connected (single-component), carbon-containing** (`neutral_single` plus the carbon rule used in `analyze_aqueous_count_domains.py`; follow that file exactly). **Gate:** on v2.0 the result must be exactly **9,044** molecules. If it isn't, stop and debug before anything else.
4. Add columns: `inchikey, canonical_smiles, name, logS, source, aqsoldb_logS, bigsoldb_logS, heavy_atoms, mw, clogp, scaffold`. Save the team audit dict to `results/cohort_audit_{v20,v22}.json`.

**5.2 Names (`names.py`).** Names come with the data: AqSolDB `Name` and BigSolDB `Compound_Name` (already carried into the rows by `prepare_water`). For any molecule still missing a name, try BigSolDB v2.2 `PubChem_CID` and PubChem via `pubchempy` (cache to `data/interim/names_cache.json`, rate-limit, retries). Add a `name_source` column and report name coverage. Expect near-full coverage.

**5.3 Noise floor (`noise_floor.py`).** Start from the team's audit, which already reports the AqSolDB-vs-BigSolDB overlap (`overlap_median_absolute_logS_difference`, `overlap_absolute_logS_difference_95pct`). Extend it: for molecules with measurements from ≥ 2 distinct sources (AqSolDB vs BigSolDB, and between BigSolDB `Source` articles), compute pairwise differences between source-level values. Estimate σ_aleatoric = std(diff)/√2 and an MAE floor ≈ mean|diff|/√2 (under Gaussian noise, also report σ·√(2/π)). Save `results/noise_floor.json` with n molecules, n pairs and bootstrap 95% CIs.

### Stage 2 — Splits (`make splits`)
All splits are 5-fold, saved as lists of InChIKeys per fold in `splits/*.json`, with a fixed seed. Within each training fold, hold out 10% (same split type) as inner validation for early stopping and hyperparameter selection.
- **random:** match the team's scheme: 5-fold molecule CV repeated 5 times, built the way `benchmark_aqueous_count_regression.py` builds its folds (seed 20261022). On v2.0, verify that your fold assignment reproduces the team's saved `results/expanded-nannoolal-regression/folds.json` (`training_indices` / `test_indices`). All 5 repeats for cheap models (probes, ridge, GC, ESOL); repeat 0 only for Chemprop, the GNN and LoRA.
- **scaffold:** Bemis–Murcko scaffold (RDKit `MurckoScaffold`, acyclic molecules share the empty scaffold). Assign scaffold groups to folds greedily, largest first, balancing fold sizes (GroupKFold-style). Folds must be scaffold-disjoint.
- **size:** sort by heavy-atom count; the test set is the largest 20% of molecules (single split, no folds), and train is the rest. This tests extrapolation to larger molecules.
Write `results/split_stats.csv` (fold sizes, scaffold counts, logS mean/std per fold).

### Stage 3 — Baselines (`make baselines`)
For every split and fold, write per-molecule predictions to `results/preds/{model}_{split}_fold{k}_seed{s}.csv` with columns `inchikey, y_true, y_pred`.
Follow the team's conventions throughout: predictions that are nonfinite or outside **−30 ≤ logS ≤ 3** are **invalid, not clipped**. Count them and report them, and compute matched metrics on molecules valid for every compared model.

1. **Mean:** training-fold mean.
2. **ESOL (frozen):** reuse the team's `scripts/benchmark_esol.py` calculator (Patrick Walters's RDKit-refitted coefficients, loaded from `solubility/provenance/esol-reference/`) as the main ESOL, and the original Delaney coefficients on RDKit descriptors as the labeled sensitivity check, exactly as the team does. Import the calculator class; don't run its training or demo code. **ESOL (refit):** the same 4 descriptors, linear regression on the training fold.
3. **Element counts + size/ridge** (team model, MAE 1.024 on v2.0) and **expanded Nannoolal GC, adaptive** (team headline model, MAE 0.835). Write a wrapper `gc_pfdsim.py` that imports the team's functions instead of calling their CLIs; the CLIs refuse to overwrite and are hard-wired to their own folds. Use:
   - `expanded_nannoolal_features.py` for features;
   - `benchmark_expanded_nannoolal.py` (`choose`, `fit_predict`, with its default `--minimum-molecules 20` support rule and per-fold vocabulary discovery);
   - the nested size/ridge machinery in `benchmark_aqueous_count_regression.py`.

   Then feed it our fold indices.
   - **Equivalence gate:** on v2.0 with the team's saved folds, the wrapper must reproduce MAE 0.835 ± 0.005 on the 8,128 valid molecules (and element counts 1.024). Only then run it on the scaffold and size splits and on v2.2.
   - Record per-molecule `gc_covered` (structurally representable by native and by expanded Nannoolal) for the coverage analysis. The team's `analyze_nannoolal_coverage.py` defines coverage.
   - If the equivalence gate fails after reasonable debugging, log the gap, use the closest reproduction, and say so in the report.
4. **ECFP ridge** (fair fingerprint baseline): Morgan count fingerprint, radius 2, 2048 bits; ridge with α from logspace(−2, 4) on inner validation.
5. **Our GNN from scratch (PyG)**, which continues the midway plan's graph-network direction and is a model the team built:
   - `graphs.py` converts SMILES to `torch_geometric.data.Data` following the featurization in the Oxford Protein Informatics Group (blopig) post "How to turn a SMILES string into a molecular graph for PyTorch Geometric" (2022). Atom features (one-hot): element (C, N, O, S, F, Cl, Br, I, P, B, Si, Se, other), heavy-atom degree, formal charge, hybridization, aromatic, ring membership, total H count, chirality tag; plus scaled atomic mass and van der Waals radius. Bond features: bond type, conjugated, in ring, stereo. Edges are bidirectional.
   - Unit-test the featurization against `torch_geometric.utils.from_smiles` on a few molecules (same number of atoms and edges) and on hand-checked examples (e.g. benzene, ethanol, acetic acid).
   - Model: GINE (edge-aware GIN) or an NNConv MPNN, with 3–5 message-passing layers, hidden size 128–256, sum+mean pooling, and a 2-layer MLP head. Choose depth, width, lr and dropout on inner validation (small grid of ≤ 12 configs, chosen on the random split, then frozen for the other splits).
   - Adam, lr 1e-3, batch 64, ≤ 200 epochs, early stopping (patience 20). 5 folds, repeat 0. Runs comfortably on 16 GB.
6. **Chemprop v2:** D-MPNN regression with default architecture, 100 epochs max, early stopping on inner validation, ensemble of 1, seed 0. Record wall-clock time. This is the established reference GNN against which our PyG GNN is checked: if ours is far worse (> 0.15 MAE), investigate before reporting.

### Stage 4 — Latent extraction (`make extract`)
Store each layer as `latents/{model}_{input}/layer_{k:02d}.npy` (float16, shape [N, d], row order = `cohort.parquet` order) plus `meta.json` (model id, revision hash, dtype, prompt template, pooling, N, d, n_layers, time).

**Qwen3 family** (`Qwen/Qwen3-4B` primary; `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-0.6B` for H5). bf16, `AutoModel` (base forward pass only), `output_hidden_states=True`, eval mode, `torch.inference_mode()`, no generation, no chat template:
- Inputs: `smiles`, using template `"Molecule (SMILES): {smiles}"`, for all three sizes; and `name`, using template `"Molecule: {name}"` (name-available subset), for **Qwen3-4B only** (add 1.7B/0.6B names only if time allows).
- Pooling: **mean over the tokens of the molecule string only** (exclude template tokens; compute token offsets via `return_offsets_mapping`). Also save **last-token** pooling as a secondary variant (`pool=last`) for Qwen3-4B.
- All hidden states: embedding output + every transformer layer. Read `num_hidden_layers` and `hidden_size` from each `config.json`; don't assume. Qwen3-4B is roughly 36 layers × 2,560 dims.
- **16 GB memory plan:** Qwen3-4B bf16 weights ≈ 8 GB. Batch size 32 (lower to 8 if OOM), max length 256 tokens, and move each layer's pooled output to CPU immediately; never keep the full hidden-state tensors for a batch on the GPU. Log truncations (expect none).
- Expected storage at N ≈ 9k: Qwen3-4B ≈ N × 37 × 2,560 × 2 bytes ≈ 1.7 GB per input/pooling variant; smaller models much less.

**MolFormer-XL** (`trust_remote_code=True`, its own tokenizer):
- Input: canonical SMILES. Pooling: attention-mask mean over tokens (exclude special tokens). All hidden states (embedding + 12 layers, d = 768; verify).
- **Random-weights control:** same architecture from config with seed 0 init, same extraction.

Unit-test the pooling (`tests/test_pooling.py`): template tokens excluded, padding excluded, deterministic outputs.

### Stage 5 — Probes (`make probes`)
For each (model, input, pooling) × layer × split × fold (× seed for random):
- Standardize features (fit on train). **Ridge** with α from logspace(−1, 5) (13 values) selected on inner validation. Then refit on train + inner validation and predict test.
- **MLP probe** (layer sweep on the scaffold split only, plus the best layer on all splits): PCA to 256 dims (fit on train), then 1 hidden layer of 256, ReLU, dropout 0.1, Adam lr 1e-3, weight decay 1e-4, early stopping on inner validation (patience 20, max 300 epochs).
- **Control task:** ridge on permuted training labels at the best layer.
- Save per-layer metrics to `results/probes_layerwise.csv` (model, input, pool, layer, layer_frac = layer/n_layers, split, fold, seed, probe, MAE, RMSE, R2, within10x) and per-molecule predictions for each model's best layer.
- **Best layer** is chosen by mean **inner-validation** MAE on the scaffold split, never by test MAE. Store it in `results/best_layers.json`.

### Stage 6 — LoRA fine-tuning (`make lora`)
- Choose between Qwen3-4B (SMILES) and MolFormer by lower scaffold-split best-layer probe MAE (ties → MolFormer, since it is cheaper). Document the choice.
- **16 GB plan for Qwen3-4B:** truncating at the best layer removes the layers above it (less memory). bf16 weights, gradient checkpointing, batch 16 with gradient accumulation 2 (effective 32), max length 128. Profile one step first; if peak memory exceeds ~14.5 GB, use QLoRA (4-bit NF4 base, bf16 adapters) and note it in the report.
- Architecture: truncate the encoder at the best layer (per arXiv 2506.06443: fine-tuning up to an intermediate layer often beats the full encoder), masked-mean pool, then linear head (or a 2-layer MLP head of 256).
- PEFT LoRA on attention projections (Qwen3: `q_proj, k_proj, v_proj, o_proj`; MolFormer: inspect module names and target query/key/value/output), rank r ∈ {4, 16}, α = 2r, dropout 0.05. Head lr 1e-3, LoRA lr 1e-4, AdamW, cosine schedule, warmup 5%, effective batch 32, max 20 epochs, early stopping on inner-validation MAE (patience 3).
- Run on scaffold and random splits, 5 folds, seed 0. Also run **head-only** (frozen encoder, same truncation) as the matched comparison.
- If Qwen3-4B LoRA still OOMs: QLoRA, then r = 4 only, then batch 8 with accumulation 4, then fall back to MolFormer (or Qwen3-1.7B). Log every step.

### Stage 7 — Analyses (`make analysis`)
1. **Main table** (`results/main_table.csv`): for every model × split, MAE/RMSE/R²/within-10× as mean ± fold std. Models: Mean, ESOL (frozen), ESOL (refit), element counts, expanded-Nannoolal GC, ECFP ridge, our PyG GNN, Chemprop, Qwen3-4B-SMILES probe (best layer), Qwen3-4B-SMILES probe (last layer), Qwen3-4B-name probe (name subset), Qwen3-1.7B and Qwen3-0.6B SMILES probes (best layer), MolFormer probe (best layer and last layer), MolFormer random-weights probe (best layer), LoRA (r = 4, r = 16), head-only.
2. **H1:** layer curves, best vs last layer with fold std, plus a paired per-fold difference.
3. **H2:** restrict all compared models to the name-available subset; paired Wilcoxon on per-molecule absolute errors; also the AqSolDB vs BigSolDB-only breakdown for Qwen3-4B-name.
4. **H3:** Δ(scaffold − random) per model with fold-bootstrap 95% CIs (resample folds × molecules within folds, 2,000 resamples).
5. **H4 learning curves:** scaffold split; subsample each training fold to {1, 5, 10, 25, 50, 100}% (3 subsample seeds; the inner validation set stays fixed). Models: expanded-Nannoolal GC, ECFP ridge, our PyG GNN and Chemprop (graph models at fractions ≥ 5% only; 1% may be degenerate, and note it if so), best-layer probes for Qwen3-4B-SMILES and MolFormer.
6. **Size analysis:** MAE vs heavy-atom bins (≤ 10, 11–17, 18–25, 26–35, > 35) on the scaffold split; plus results on the size split.
7. **Coverage analysis:** MAE on GC-covered vs GC-uncovered molecules (requires the team's GC coverage flag; skip with a note if using the proxy).
8. **Noise-floor comparison:** each model's MAE minus the noise-floor MAE.
9. **Efficiency:** wall-clock time and GPU-hours per model (train and inference) in `results/costs.csv`. Compare cost at comparable accuracy, as the course guidelines require for any efficiency claim.
10. **Stretch — UNIFAC transfer:** only if the core is done. The team's transfer study lives in `external/pfdsim/solubility/` (`benchmark_solubility_transfer.py`, saved results in `results/unifac-transfer-results/`, the per-solvent multiplier and cLogP-slope baselines in `results/solvent-multiplier-results/` and `results/logp-transfer-supported-results/`). Its shared UNIFAC files come from the full clone (or `pull_pfdsim_dependencies.py`). Use a fresh output directory, since the scripts refuse to overwrite. Feed best-model predicted aqueous logS through that pipeline on its existing transfer benchmark; compare to UNIFAC driven by measured aqueous logS (midway MAE ≈ 0.37–0.40) and to the per-solvent multiplier baselines. Evaluation only.
11. **H5 model-size sweep:** best-layer MAE vs parameter count for Qwen3-0.6B/1.7B/4B on the scaffold split, with fold std.
12. **Stretch — second LLM family:** repeat the layer sweep with another open LLM that fits in 16 GB in bf16 (≤ ~4B parameters, e.g. Llama 3.2 3B or Phi-4-mini), if access and time allow.

`aggregate.py` writes `results/summary.json`: the single file the report's numbers come from (§7.2).

### Stage 8 — Figures and tables (`make figures`)
Vector PDFs for the report plus PNGs at 300 dpi for slides. Consistent model colors across all figures (define once in `configs/figures.yaml`). Colorblind-safe palette, labeled axes with units, no chart titles inside report figures (captions carry them), font size readable at NeurIPS column width.

| ID | Figure | Spec |
|---|---|---|
| F1 | Pipeline schematic | Molecule → {Qwen3 (SMILES / name), MolFormer} → per-layer pooled latents → probe/LoRA → logS; baselines alongside. Draw with matplotlib or TikZ |
| F2 | **Layer sweep (H1, H5)** | Two panels. (a) x = relative depth (layer/n_layers), y = scaffold-split test MAE (mean ± fold std band). Lines: Qwen3-4B-SMILES, Qwen3-4B-name, MolFormer, MolFormer-random. (b) The same axes for Qwen3-0.6B/1.7B/4B (SMILES) to show the size trend. Horizontal dashed lines: GC, Chemprop, ECFP, noise floor. Mark each best layer |
| F3 | Random vs scaffold (H3) | Paired dot plot: each model's MAE on random and scaffold connected by a line, sorted by Δ |
| F4 | **Learning curves (H4)** | x = training fraction (log scale), y = MAE, one line per model with bands |
| F5 | **Name vs SMILES (H2)** | Bar/dot plot of MAE on the name subset for Qwen3-4B-SMILES, Qwen3-4B-name and MolFormer, split by AqSolDB vs BigSolDB-only |
| F6 | Parity plots | 2×2: GC, Chemprop, best probe, LoRA (scaffold split), with the y = x line and ±1 log band, colored by density |
| F7 | Error vs size | MAE per heavy-atom bin for the main models |
| F8 (appendix-style, slides only if pages are tight) | Probe selectivity | Real vs permuted-label MAE per model |

| ID | Table | Content |
|---|---|---|
| T1 | Dataset | Cohort size, sources, filters, name coverage, scaffold count, logS range, noise floor |
| T2 | **Main results** | Model × {random, scaffold, size} MAE ± std (bold best; underline within 1 std of best) |
| T3 | LoRA vs head-only vs frozen probe | Scaffold and random; trainable params; GPU-hours |
| T4 | Hypothesis scorecard | H1–H5: supported / not supported / mixed, with the deciding numbers |

### Stage 9 — Report draft (`make report`)
- NeurIPS template: use the team's midway LaTeX setup if present in the repo; otherwise obtain the current NeurIPS style file. If no network, ask the team for it. Compile with `latexmk -pdf`. **Hard 8-page limit** excluding references; check page count programmatically and fail the build if it is exceeded.
- **Numbers are never hand-typed.** `fill_numbers.py` reads `results/summary.json` and writes `report/numbers.tex` with macros (e.g. `\newcommand{\gcMAEscaf}{0.97}`); the text uses macros only. The figures included are the generated PDFs.
- Sections (follow the course guidelines):
  1. **Introduction** (~0.75 p): question, why solubility matters, why frontier latents (professor's suggestion; cheap reuse of pretraining), 3–4 bullet contributions stating actual findings.
  2. **Background & related work** (~1 p): solubility prediction (ESOL, GC, fastsolv/Chemprop on BigSolDB, noise near 0.5–1 log units); molecular foundation models (MolFormer); LLMs on molecules; probing methodology (Alain & Bengio; control tasks); intermediate-layer results (arXiv 2506.06443); LLM molecular text representations (arXiv 2606.03057). State the gap precisely.
  3. **Data** (~0.75 p): sources, filters, deduplication, noise floor, names, splits (T1).
  4. **Methods** (~1.25 p): baselines; latent extraction (templates, pooling, layers); probes and selection protocol; controls; LoRA; metrics and statistics. Include the **change from the midway plan** (GDB-17 pretraining dropped, and why) as one short paragraph, since informative changes of approach are valued.
  5. **Results** (~2.5 p): T2, F2, F3, F4, F5, T3, and the hypothesis scorecard T4. Interpret each soberly; give effect sizes relative to fold std and the noise floor.
  6. **Discussion & limitations** (~1 p): what the layer profile suggests; memorization/leakage; single-temperature water-only scope; 2D-only models (no conformers, no crystal packing or melting point, a known physical limit for solid solubility); dataset noise; small number of models; compute caveats.
  7. **Contributions & acknowledgments:** placeholders `[TEAM TO FILL]` for each member; an **AI-use disclosure** stating that a Claude Code agent implemented the pipeline and drafted the report, and that the team verified the code, results and citations (the team must edit this to be accurate).
  8. **Code & reproducibility:** repo link placeholder, plus `make all`.
  9. **References:** `refs.bib` from §11.
- Also write `slides/outline.md`: 12–15 slides for a 10–20 minute talk (question → background → data/noise floor → method → H1–H5 results with F2/F3/F4/F5 → limitations → one takeaway), with speaker notes and a suggested split of slides among the three members.

---

## 6. Compute and time budget (estimates; log actuals)

| Stage | Hardware | Estimate |
|---|---|---|
| Cohort, splits, names | CPU | < 1 h (name lookup is network-bound) |
| ESOL / GC / ECFP | CPU | minutes |
| Chemprop (3 splits × 5 folds) | GPU | 1–3 h |
| Qwen3-4B extraction (SMILES + name, 2 poolings) | GPU, ~9–11 GB peak | < 1 h |
| Qwen3-1.7B / 0.6B extraction (SMILES) | GPU | < 30 min total |
| MolFormer (+ random) extraction | GPU | minutes |
| Ridge probes (all layers × splits × folds × seeds) | CPU, parallel | 1–3 h; parallelize with joblib |
| MLP probes | GPU/CPU | 1–2 h |
| Learning curves | mixed | 2–4 h |
| LoRA (2 ranks × 2 splits × 5 folds + head-only) | GPU, 16 GB | Qwen3-4B: 5–10 h; MolFormer: 1–2 h |

If the total projects beyond budget, cut in this order: second LLM family → UNIFAC stretch → Qwen3-4B last-token pooling → MLP layer sweep (keep best-layer MLP only) → LoRA random split (keep scaffold) → LoRA r = 16.

---

## 7. Output contracts

### 7.1 Per-run prediction files
`results/preds/{model}_{split}_fold{k}_seed{s}.csv`: `inchikey, y_true, y_pred`. Every metric is recomputed from these by `metrics.py`; no model reports its own metrics directly into tables.

### 7.2 `results/summary.json`
Nested: `{dataset: {...}, noise_floor: {...}, main: {model: {split: {mae_mean, mae_std, rmse_mean, r2_mean, within10x_mean, n}}}, layerwise: {...}, best_layers: {...}, hypotheses: {H1: {supported: bool|"mixed", evidence: {...}}, ...}, learning_curves: {...}, size: {...}, coverage: {...}, costs: {...}}`.

---

## 8. Fallbacks (apply in order and document)

| Problem | Fallback |
|---|---|
| Qwen3-4B OOMs during extraction even at batch 1 | Qwen3-1.7B becomes the primary LLM, noted as such; keep the hypotheses unchanged (H5 uses 0.6B vs 1.7B) |
| PubChem unreachable | Names from AqSolDB only; H2 on that subset; note the reduced N |
| Team repo won't clone or its code won't import | Check `external/pfdsim/pyproject.toml` for the environment and install its dependencies (numba, openpyxl). If still broken, implement a clearly labeled GC-proxy (RDKit `fr_*` fragment counts + heavy-atom count, ridge) and skip the coverage analysis; flag it at the top of `PROGRESS.md` |
| GC wrapper misses the 0.835 equivalence gate | Use the closest reproduction, report the gap, and also report the team's saved v2.0 random-split predictions as the reference number |
| BigSolDB v2.2 unavailable or breaks the team's code | Run everything on v2.0 (the team's data) and say so |
| Chemprop install fails | Report without it; ECFP ridge remains the learned-from-scratch-style reference; note in limitations |
| LoRA unstable | Lower lr (5e-5), freeze more layers, r = 4; else report head-only and probes |
| A whole model arm fails | Minimum viable project = MolFormer layer sweep + random-weights control vs GC/ESOL/ECFP/Chemprop across splits + noise floor. Still a complete report |

---

## 9. Tests (`pytest` must pass before `make report`)
- `test_cohort.py`: no duplicate InChIKeys; all filters applied; logS finite and within [−13, 3].
- `test_splits.py`: folds partition the cohort; no InChIKey overlap between train and test; scaffold folds are scaffold-disjoint; size split test set = top 20% by heavy atoms; inner validation ⊂ train.
- `test_pooling.py`: template and padding tokens excluded; pooled vector equals a manual mean on a toy example; deterministic across runs.
- `test_metrics.py`: metric functions on known toy inputs; within-10× = |error| ≤ 1.

---

## 10. README requirements
Setup, data acquisition (or where to place files), hardware used, `make all` and per-stage commands, expected runtimes, output locations, how numbers flow into the report, known deviations from the plan.

---

## 11. References to include (verify each before final; mark `% TODO VERIFY` if unsure)
- Delaney 2004, ESOL, *J. Chem. Inf. Comput. Sci.* 44(3):1000–1005.
- Sorkun, Khetan & Er 2019, AqSolDB, *Scientific Data* 6:143.
- Krasnov et al. 2025, BigSolDB 2.0, *Scientific Data* 12:1236 (cite v2.2 per the team's data version if it has its own record).
- Attia et al. 2025, data-driven organic solubility at the limit of aleatoric uncertainty (fastsolv), *Nature Communications* 16:7497.
- Heid et al. 2024, Chemprop, *J. Chem. Inf. Model.* 64(1):9–17.
- Nannoolal et al. 2004, group contributions, *Fluid Phase Equilibria* 226:45–63.
- Fredenslund, Jones & Prausnitz 1975, UNIFAC, *AIChE J.* 21(6):1086–1099 (only if the stretch runs).
- Ross et al. 2022, MolFormer, *Nature Machine Intelligence* 4:1256–1264.
- Qwen Team 2025, Qwen3 Technical Report, arXiv:2505.09388.
- Hu et al. 2022, LoRA, ICLR 2022.
- Alain & Bengio 2016, linear classifier probes, arXiv:1610.01644.
- Hewitt & Liang 2019, control tasks for probes, EMNLP 2019.
- Bemis & Murcko 1996, molecular frameworks, *J. Med. Chem.* 39(15):2887–2893.
- arXiv:2506.06443, superior molecular representations from intermediate encoder layers.
- arXiv:2606.03057, rethinking molecular text representations for LLMs.
- Fey & Lenssen 2019, PyTorch Geometric, ICLR 2019 Workshop on Representation Learning on Graphs and Manifolds.
- Xu et al. 2019, How Powerful are Graph Neural Networks? (GIN), ICLR 2019; Hu et al. 2020, Strategies for Pre-training Graph Neural Networks (GINE), ICLR 2020.
- Walters, ESOL refit with RDKit (software / blog; the team's `provenance/esol-reference/` has the revision; cite as software).
- The team's own pfdsim repo (https://github.com/pfdsim/pfdsim), cited at the exact commit used.
- Nguyen et al. 2026, EnSol, arXiv:2609.21151 (from the midway; **verify it exists** before citing).

---

## 12. Definition of done
- [ ] `make all` runs clean from downloads (Stage 0); `pytest` passes; `data/raw/SOURCES.md` lists every source with hash.
- [ ] Gates passed and logged: v2.0 cohort = 9,044; random folds match the team's `folds.json`; GC wrapper reproduces 0.835 (and element counts 1.024).
- [ ] `results/summary.json`, all prediction files, `run_manifest.json`, `costs.csv` exist.
- [ ] F1–F7 and T1–T4 generated from results.
- [ ] Peak GPU memory per stage logged in `run_manifest.json` (all ≤ 16 GB).
- [ ] Hypothesis scorecard filled with decision-rule outcomes (no post-hoc rule changes).
- [ ] `report/main.pdf` compiles, ≤ 8 pages before references, all numbers via macros, `[TEAM TO FILL]` only in contributions/acknowledgments/repo link.
- [ ] `slides/outline.md` written.
- [ ] `PROGRESS.md` summarizes what ran, deviations, failures and open questions for the team.
- [ ] `FAILURES.md` lists anything skipped or broken, and the report says so too.