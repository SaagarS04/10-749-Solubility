# Validation RMSE selection reassessment

Retrospective validation analysis of 35 saved EnSol training histories. Epoch selection now minimizes validation RMSE, with the earliest epoch used for exact ties. MAE, Spearman and NLL are taken from that same epoch; they are not independently optimized. Previously reported test results still belong to the original selected checkpoints and cannot be reassigned to these epochs.

## Matched pretraining comparison

The main comparison uses seeds 42, 43 and 44 with the same descriptor hybrid, 30-epoch budget, Adam learning rate 1e-4 and batch size 32. Auxiliary pretraining tasks and compute differ. Standard deviations describe initialization and training variation on one fixed solute split.

| Pretraining | Previous mean RMSE | RMSE selected mean ± sample SD | MAE at selected epoch |
|---|---:|---:|---:|
| No pretraining | 0.8328 | 0.8301 ± 0.0078 | 0.5893 |
| Aqueous pretraining | 0.8201 | 0.8173 ± 0.0185 | 0.5832 |
| Solvation pretraining | 0.8160 | 0.8114 ± 0.0107 | 0.5793 |

| Comparison | Paired RMSE changes for seeds 42, 43, 44 | Mean change | Seeds improved |
|---|---|---:|---:|
| Aqueous pretraining minus No pretraining | -0.0065, -0.0255, -0.0063 | -0.0128 | 3/3 |
| Solvation pretraining minus No pretraining | -0.0273, -0.0196, -0.0092 | -0.0187 | 3/3 |
| Solvation pretraining minus Aqueous pretraining | -0.0208, +0.0058, -0.0029 | -0.0059 | 2/3 |

## Recent seed 42 pilots

| Run | Previous epoch / RMSE | RMSE epoch / RMSE | MAE | Spearman | Checkpoint retained |
|---|---:|---:|---:|---:|---|
| AdamW decay 0.01 | 3 / 0.8233 | 8 / 0.8085 | 0.5724 | 0.7952 | No |
| Sequential pretraining | 1 / 0.8255 | 15 / 0.8140 | 0.5699 | 0.7965 | No |
| Lower encoder LR | 9 / 0.8408 | 14 / 0.8390 | 0.5983 | 0.7799 | No |
| Solvation Adam | 9 / 0.8198 | 8 / 0.8093 | 0.5703 | 0.7945 | No |

AdamW decay 0.01 and Adam are close in seed-42 minimum RMSE; this does not establish a reproducible optimizer improvement. The earlier decay-0.0001 run was numerically ineffective in float32 and is retained only as a historical control.

## Checkpoints and interpretation

Only retained best and latest checkpoint files were inspected. A matching epoch means the selected weights remain available; otherwise recovery requires rerunning the original training trajectory. A recorded validation minimum alone cannot produce predictions or an ensemble. No reruns or new test evaluations were launched.

Changing the criterion after examining many runs makes these results exploratory. Epoch-wise minima have validation selection bias. Different architecture budgets, training subsets and continued trajectories are listed separately below and must not be pooled as independent replicates. The warm-start distance controls include their saved initial epoch-zero validation result. Auxiliary pretraining histories and FASTSOLV ensemble metrics are excluded because they are different tasks or do not provide equivalent per-epoch EnSol histories.

The future protocol uses validation RMSE as the primary checkpoint criterion and saves the selected weights. The training command now supports `--selection-metric rmse`; use this flag in a separate run directory. Historical runners retain their Spearman default, and changing the metric while resuming an existing run is rejected.

## Complete history inventory

| Run | Seed | Training epochs | RMSE epoch | Validation RMSE | MAE | Spearman | Checkpoint retained |
|---|---:|---:|---:|---:|---:|---:|---|
| ensol | 42 | 10 | 8 | 0.8447 | 0.6055 | 0.7809 | Yes |
| ensol | 43 | 10 | 4 | 0.8845 | 0.6361 | 0.7376 | Yes |
| ensol | 44 | 10 | 4 | 0.8747 | 0.6452 | 0.7466 | Yes |
| ensol_adamw_finetuning/finetuning | 42 | 30 | 8 | 0.8093 | 0.5703 | 0.7945 | No |
| ensol_adamw_finetuning_wd_0p01/finetuning | 42 | 30 | 8 | 0.8085 | 0.5724 | 0.7952 | No |
| ensol_adapter_solvation | 42 | 30 | 29 | 0.8255 | 0.5656 | 0.7824 | No |
| ensol_aqueous_replication/seed_43/finetuning | 43 | 30 | 2 | 0.7960 | 0.5749 | 0.7987 | Yes |
| ensol_aqueous_replication/seed_44/finetuning | 44 | 30 | 3 | 0.8259 | 0.5946 | 0.7804 | No |
| ensol_aqueous_transfer/finetuning | 42 | 30 | 12 | 0.8300 | 0.5802 | 0.7814 | Yes |
| ensol_combined_transfer/finetuning | 42 | 30 | 15 | 0.8140 | 0.5699 | 0.7965 | No |
| ensol_contextual | 42 | 10 | 9 | 0.8630 | 0.6514 | 0.7541 | No |
| ensol_data_scaling/fraction_25 | 42 | 30 | 3 | 0.9628 | 0.7239 | 0.6805 | Yes |
| ensol_data_scaling/fraction_50 | 42 | 30 | 5 | 0.8948 | 0.6410 | 0.7291 | Yes |
| ensol_distance_control/real | 42 | 10 | 0 | 0.8447 | 0.6055 | 0.7809 | Yes |
| ensol_distance_control/zero | 42 | 10 | 0 | 0.8447 | 0.6055 | 0.7809 | Yes |
| ensol_frozen_solvation | 42 | 30 | 1 | 0.8323 | 0.5852 | 0.7815 | No |
| ensol_gentle_finetuning/finetuning | 42 | 30 | 14 | 0.8390 | 0.5983 | 0.7799 | No |
| ensol_geometry/bond_only | 42 | 10 | 7 | 0.8885 | 0.6549 | 0.7408 | No |
| ensol_geometry/early | 42 | 10 | 2 | 0.8919 | 0.6769 | 0.7173 | No |
| ensol_geometry/late | 42 | 10 | 5 | 0.8800 | 0.6379 | 0.7325 | No |
| ensol_hybrid | 42 | 30 | 28 | 0.8366 | 0.5986 | 0.7769 | No |
| ensol_hybrid_ensemble/seed_43 | 43 | 30 | 2 | 0.8215 | 0.5796 | 0.7798 | No |
| ensol_hybrid_ensemble/seed_44 | 44 | 30 | 23 | 0.8321 | 0.5897 | 0.7711 | No |
| ensol_hybrid_ensemble/seed_45 | 45 | 30 | 8 | 0.8142 | 0.5872 | 0.7904 | Yes |
| ensol_long/early | 42 | 30 | 5 | 0.8697 | 0.6518 | 0.7584 | No |
| ensol_long/original | 42 | 30 | 8 | 0.8447 | 0.6055 | 0.7809 | Yes |
| ensol_long/sandwich | 42 | 30 | 19 | 0.8639 | 0.6368 | 0.7665 | Yes |
| ensol_pretrained | 42 | 10 | 7 | 0.8810 | 0.6374 | 0.7378 | No |
| ensol_pretrained | 43 | 10 | 5 | 0.8696 | 0.6392 | 0.7481 | Yes |
| ensol_pretrained | 44 | 10 | 4 | 0.8526 | 0.6287 | 0.7572 | No |
| ensol_solvation_replication/seed_43/finetuning | 43 | 30 | 2 | 0.8019 | 0.5709 | 0.7953 | No |
| ensol_solvation_replication/seed_44/finetuning | 44 | 30 | 20 | 0.8230 | 0.5969 | 0.7813 | No |
| ensol_solvation_transfer/finetuning | 42 | 30 | 8 | 0.8093 | 0.5703 | 0.7945 | No |
| ensol_stacked/early | 42 | 10 | 5 | 0.8697 | 0.6518 | 0.7584 | No |
| ensol_stacked/sandwich | 42 | 10 | 6 | 0.8794 | 0.6544 | 0.7620 | Yes |

![Validation comparisons](../figures/ensol_rmse_reassessment.png)

[Machine readable audit](../evidence/artifacts/rmse_reassessment/reassessment.json)
