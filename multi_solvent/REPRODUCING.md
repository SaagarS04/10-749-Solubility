# Reproducing the multi-solvent results

These instructions cover the EnSol and FastSolv experiments on BigSolDB v2.2 and the external SolProp and Leeds benchmarks. The repository's root README covers the separate aqueous project.

## Verify the reported results

From the repository root, run:

```sh
cd multi_solvent
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify_results.py
.venv/bin/python -m pytest tests/ -q
```

The verifier checks the archived files and recalculates the EnSol ensemble scores from the saved predictions for BigSolDB and the strict external evaluation. The [report data index](../report/multi_solvent_data/README.md) identifies the inputs for the other tables and figures.

| Report result | Saved data and scoring |
| --- | --- |
| Original EnSol | [Three-seed summary](evidence/artifacts/ensol/ensol_three_seed_summary.json) for BigSolDB. Run seeds 42–44 independently and take the arithmetic mean of their test RMSEs. The report's overall RMSEs were 0.883 on BigSolDB, 1.222 on SolProp and 0.969 on Leeds. |
| EnSol + Mordred, pretraining and FastSolv | [BigSolDB predictions](../report/multi_solvent_data/internal_predictions.csv.gz) and [external scores](../report/multi_solvent_data/external.csv). For each ensemble, average predictions per test row before taking RMSE. Use the external filter labeled `Exclude BigSolDB training solutes` for the main report. It retains 1,751 SolProp rows and 1,203 Leeds rows. |
| Training coverage | [Coverage score export](../report/multi_solvent_data/training_coverage_test.csv). Select `sweep=experiments` and budgets of 500, 2,000, 5,000, 8,000 and 11,313 training experiments. The blue curve is the seed-42 EnSol run and the red curve is the four-model FastSolv ensemble. |
| MolFormer embeddings in EnSol | [Matched held-out scores](../report/multi_solvent_data/molformer_heldout_test.csv) contain the seed-42 control without embeddings and the three seed-42 fusion variants. The separate [ensemble score export](../report/multi_solvent_data/solvation_ensemble_benchmarks.csv) supplies the solvation-pretrained reference. Select `dataset=BigSolDB test` and `model=5-epoch ensemble`. |
| Measurement disagreement | [Cross-dataset matching results](../report/multi_solvent_data/matching_rules.json) and [within-BigSolDB repeat results](../report/multi_solvent_data/repeat_coverage.json). The model RMSEs in the repeat comparison use the 852 BigSolDB test rows that participate in exact-temperature repeats. |

The archive also contains a [stricter external analysis](report/external_solubility_validation.md), which excludes overlap with all BigSolDB partitions and the pretraining data. Its smaller cohorts and scores are reported separately. The [historical figure script](../report/make_multi_solvent_figures.py) regenerates the earlier repository figure set. Use the score exports above for the later training-coverage and MolFormer figures.

## Rebuild the downstream split and descriptors

Run subsequent commands from `multi_solvent/` with the environment created above.

1. Download [BigSolDB v2.2](https://zenodo.org/records/22648301) and put `BigSolDBv2.2.csv` in `data/raw/`. The expected MD5 is `a1e12ae9575319ac4f89fea6a63a6422`.
2. Prepare the split with the original split seed. This should produce 98,294 training, 12,650 validation and 11,305 test rows. Compare `data/processed/split_manifest.csv.gz` against the [archived split manifest](evidence/data/processed/split_manifest.csv.gz) by reading the CSV contents.

```sh
.venv/bin/python -m baseline.prepare --seed 3511 --skip-descriptors
```

3. Generate the 1,613 Mordred descriptors in the separate descriptor environment. Keeping this environment separate preserves the RDKit version used for graph training.

```sh
python3.11 -m venv .venv-descriptors
.venv-descriptors/bin/python -m pip install 'fastprop==1.2.2' \
  'mordredcommunity==2.0.7' 'rdkit==2026.9.1'
.venv-descriptors/bin/python - <<'PY'
from pathlib import Path
from baseline.prepare import descriptors

processed = Path("data/processed")
descriptors(processed / "dataset.csv.gz", processed / "mordred_2d.csv")
PY
```

## Retrain on BigSolDB

The graph-only EnSol run uses the historical ten-epoch setup with validation Spearman checkpoint selection. FastSolv uses the four seeds and settings in its [archived configuration](evidence/outputs/fastsolv_baseline_config.json).

```sh
for seed in 42 43 44; do
  .venv/bin/python -m ensol.train --device cpu --seed "$seed" \
    --epochs 10 --selection-metric spearman_r --output-dir artifacts/reproduction/original
done

.venv/bin/python -m baseline.train --device cpu \
  --seeds 3511 3512 3513 3514 --output-dir artifacts/reproduction/fastsolv
```

For the transfer comparison, first prepare the pretraining data. Place the original [SolProp v1.2 archive](https://zenodo.org/records/5970538) and [AqSolDB CSV](https://github.com/mcsorkun/AqSolDB) in `data/external_audit/raw/` as `SolProp_v1.2.zip` and `AqSolDB.csv`. Extract the following SolProp files under `data/external_audit/raw/solprop/` using the filenames below. Use the ZIP directly for CombiSolv-QM. Its expected MD5 is `677d6f107df6fbd0e6d3963e32f06bdb`.

| Entry under `SolProp_v1.2/Data/` | Local filename |
| --- | --- |
| `AqueousSolu.csv` | `SolProp_v1.2__Data__AqueousSolu.csv` |
| `CombiSolu-Exp.csv` | `SolProp_v1.2__Data__CombiSolu-Exp.csv` |
| `CombiSolu-Exp-HighT.csv` | `SolProp_v1.2__Data__CombiSolu-Exp-HighT.csv` |

```sh
.venv/bin/python -m baseline.audit_external
.venv/bin/python -m pretraining.prepare_aqueous_pilot
.venv/bin/python -m pretraining.prepare_solvation

for seed in 42 43 44; do
  run="artifacts/reproduction/seed_${seed}"

  .venv/bin/python -m pretraining.train_aqueous --seed "$seed" \
    --output-dir "$run/aqueous_pretraining"
  .venv/bin/python -m pretraining.train_solvation --seed "$seed" \
    --output-dir "$run/solvation_pretraining"

  .venv/bin/python -m ensol.train --device cpu --cpu-threads 6 --seed "$seed" \
    --epochs 30 --selection-metric rmse --descriptor-hybrid \
    --output-dir "$run/no_pretraining"
  .venv/bin/python -m ensol.train --device cpu --cpu-threads 6 --seed "$seed" \
    --epochs 30 --selection-metric rmse --descriptor-hybrid \
    --aqueous-pretrained-solute "$run/aqueous_pretraining/solute_encoder.pt" \
    --output-dir "$run/aqueous"
  .venv/bin/python -m ensol.train --device cpu --cpu-threads 6 --seed "$seed" \
    --epochs 30 --selection-metric rmse --descriptor-hybrid \
    --solvation-pretrained-pair "$run/solvation_pretraining/paired_encoder.pt" \
    --output-dir "$run/solvation"
done
```

Align each arm's three test prediction files by `raw_row_id`. Average `predicted_logS` per row, then take the root mean square of the differences from `measured_logS`. The published report numbers come from the archived checkpoints selected or replayed at each seed's best validation epoch. See the [selection and recovery report](report/rmse_selected_ensemble_comparison.md) for the selected epochs and [archived recovery commands](evidence/artifacts/ensol_rmse_recovery/) for the original paths and options.

The raw inputs, exact descriptor caches, original checkpoints and MolFormer embeddings are stored outside Git. The training commands document a fresh run of the core BigSolDB experiments. The saved evidence supports checking the reported results. Full retraining of the later coverage and MolFormer experiments requires their original run inputs and scripts.
