# Gentler fine-tuning pilot

Seed 42; identical solvation source, dataset split, architecture, batch size and 30-epoch budget. Adam uses 1e-5 for the six pretrained graph/attention modules and 1e-4 for all fresh modules. The control uses 1e-4 throughout. Checkpoints are selected by validation Spearman; no new test evaluation.

| Method | Selected epoch | Validation RMSE | MAE | Spearman | NLL |
|---|---:|---:|---:|---:|---:|
| uniform_lr | 9 | 0.8198 | 0.5746 | 0.7980 | 10.2996 |
| differential_lr | 9 | 0.8408 | 0.5914 | 0.7816 | 9.6749 |

One exploratory seed cannot establish consistent improvement or isolate the cause of any effect.

![Learning curves](../figures/ensol_gentle_finetuning_learning_curves.png)
