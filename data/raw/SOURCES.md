# Data sources (Stage 0, acquired 2026-11-09)

All hashes are of the files as stored in `data/raw/`. Every file is byte-identical to its public
original (md5 cross-checked against Harvard Dataverse / Zenodo where the API was reachable).

## Team baseline repository

- URL: https://github.com/pfdsim/pfdsim.git
- Commit: `cc6b9c6aeee7c764eee47fbaa2e94a79abd287e2` (committed 2026-10-31T01:21:09-04:00)
- Location: `external/pfdsim` (read-only). Cloned with `git -c core.autocrlf=false` so that the team's
  manifest sha256 fingerprints, which are of LF bytes, verify on Windows.
- Clean worktree: True; index/worktree EOL mismatches: 0
- Team tests: 34 passed in 3.07s (PASS; `python -m pytest solubility/tests -q  (cwd=external/pfdsim, PYTHONUTF8=1)`)

## Files copied from the team repository

| File | Original | Rows | Bytes | sha256 | md5 | Cross-check |
|---|---|---:|---:|---|---|---|
| `data/raw/aqsoldb.csv` | [AqSolDB (Sorkun, Khetan & Er 2019)](https://doi.org/10.7910/DVN/OVHAW8) (from `solubility/data/curated-solubility-dataset.csv`) | 9,982 | 3,750,208 | `7c47e021d03a5720f53cfddb7aef90c8911ea276a36306c839798733d8630332` | `02f732e52de921b8adaf4ef03cf747bf` | Dataverse file 3407241 md5 matches (dataset v1.0, released 2019-07-18) |
| `data/raw/BigSolDBv2.0.csv` | [BigSolDB 2.0](https://doi.org/10.5281/zenodo.15094979) (from `solubility/data/BigSolDBv2.0.csv`) | 103,944 | 18,280,116 | `879f55f39db977e295c705e304d011d89d6e10da1daaa3f069181108c1de38b0` | `1e6d8a510387746e9faab5f39dc46317` | Zenodo 15094979 md5 matches |
| `data/raw/BigSolDBv2.0_densities.csv` | [BigSolDB 2.0 densities](https://doi.org/10.5281/zenodo.15094979) (from `solubility/data/BigSolDBv2.0_densities.csv`) | 2,210 | 120,029 | `02226420d9fb3294cb32211dac7f6ff7fa067511924afdb9f1893af1e334aac6` | `059ae2deadb2ad1523fd4e24b2c88133` | Zenodo 15094979 md5 matches |

## BigSolDB 2.2 (downloaded from Zenodo)

- Record 22648301, DOI 10.5281/zenodo.22648301, concept DOI 10.5281/zenodo.15094978, published 2026-09-07
- Title: BigSolDB 2.2: A Comprehensive Dataset of Solubility Values for Organic Compounds in Organic Solvents and Water at Various Temperatures
- Latest version of the concept record: True
- Column check: `BigSolDBv2.2.csv` contains every column named in AGENT_PLAN section 1.3 and no others.

| File | Rows | Bytes | sha256 | md5 | Zenodo md5 matches |
|---|---:|---:|---|---|---|
| `data/raw/BigSolDBv2.2.csv` | 125,752 | 24,678,209 | `6b63f86601369f92530bedf6b93c3fb92a2731390b28a0aabf55ad005acba401` | `a1e12ae9575319ac4f89fea6a63a6422` | True |
| `data/raw/BigSolDBv2.2_densities.csv` | 2,210 | 120,029 | `02226420d9fb3294cb32211dac7f6ff7fa067511924afdb9f1893af1e334aac6` | `059ae2deadb2ad1523fd4e24b2c88133` | True |
| `data/raw/BigSolDBv2.2_methods.csv` | 1,842 | 164,212 | `1ed6e3aadfd6095c4ff3e5f9307087ba7ec4a688201b94e8b5efc4827a635eae` | `4e7a688055d0e8ebf4c8c3a202b29b7c` | True |
| `data/raw/BigSolDBv2.2_solid_forms.csv` | 2,295 | 429,267 | `e2f62971eb32a6806daac6da4e2d39a029235b496452c4d2e03cfdf4d9df2584` | `3a077abad5373f52341f7915a9a38757` | True |
| `data/raw/BigSolDBv2.2_gamma.csv` | 59,680 | 12,728,567 | `8d6d7a06240af28316a357576fd90657699e287f09a446d3cd6f40585621e592` | `ea4f654ce347b69218a4dc22755ea5ac` | True |

Notes: `BigSolDBv2.2_densities.csv` is byte-identical to `BigSolDBv2.0_densities.csv` (same sha256).
`BigSolDBv2.2_gamma.csv` is not named in the plan; it was downloaded for completeness and is unused.

## Models (Hugging Face; weights are fetched to the HF cache in Stage 4)

- HF account: Saagar04

| Repo id | Revision | Layers | Hidden | Architecture | dtype | trust_remote_code |
|---|---|---:|---:|---|---|---|
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | 36 | 2560 | Qwen3ForCausalLM | bfloat16 | False |
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 28 | 2048 | Qwen3ForCausalLM | bfloat16 | False |
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | 28 | 1024 | Qwen3ForCausalLM | bfloat16 | False |
| `ibm-research/MoLFormer-XL-both-10pct` | `361063d0ad524ef77cf39b08469f6be770dc550f` | 12 | 768 | MolformerForMaskedLM | float32 | True |

## Environment at acquisition

- GPU: NVIDIA GeForce RTX 5070 Ti (17.09 GB); nvidia-smi: NVIDIA GeForce RTX 5070 Ti, 610.60, 16303 MiB, 1527 MiB
- Python 3.11.9, torch 2.7.1+cu128, transformers 5.12.1, rdkit 2026.09.1, numpy 2.3.1, pandas 2.3.1
- Full package list: `results/run_manifest.json` -> `stages.acquire.packages`

## Added later: Jean-Claude Bradley Open Melting Point Dataset (for the GSE physics stage, 2026-11-09)

| File | Source | Licence | md5 (figshare computed) | sha256 | Rows / molecules |
|---|---|---|---|---|---|
| `data/raw/bradley/BradleyMeltingPointDataset.xlsx` | figshare article 1031637 v2, file 1503990 (Bradley, Williams, Lang) | CC0 | `6a4690f289e8377ef333208f846bcae1` (matches) | `e8a66818…75aa12` | 28,645 rows; 377 flagged "do not use"; 19,850 molecules after RDKit parsing, InChIKey dedup (median MP) and the [-150, 450] °C range; 3,956 are in our cohort and are **excluded** from the melting-point loss |

## Added later: GDB-17 lead-like set (for the structure-only GSE pre-training variant, 2026-11-09)

| File | Source | Terms | sha256 | Use |
|---|---|---|---|---|
| `data/raw/gdb17/GDB17.50000000LL.smi.gz` (77,829,822 bytes) | Reymond group, Zenodo record 5172018 (GDB-17 lead-like subset, 100-350 MW, 1-3 cLogP, ~11 M dearomatised SMILES) | free download; cite Ruddigkeit, van Deursen, Blum & Reymond, *J. Chem. Inf. Model.* 52, 2864 (2012); **no redistribution**, not for patents | `52d1b2d8…8fcd6d` | a 200,000-molecule random sample (seed 0) with RDKit Crippen logP and Joback melting-point estimates (`data/interim/gdb17_sample.parquet`, gitignored; counts in `results/gdb17_summary.json`). No cohort molecule is used. |
