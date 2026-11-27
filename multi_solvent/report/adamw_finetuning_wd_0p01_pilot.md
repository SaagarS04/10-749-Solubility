# AdamW regularization pilot

Seed 42; identical solvation source, dataset split, architecture, batch size and 30-epoch budget. AdamW applies decoupled weight decay 0.01 to all trainable parameters, including biases, with uniform learning rate 1e-4. The control uses Adam at 1e-4 without decay. Other optimizer defaults are unchanged. Checkpoints are selected by validation Spearman; no new test evaluation.

| Method | Selected epoch | Validation RMSE | MAE | Spearman | NLL |
|---|---:|---:|---:|---:|---:|
| adam | 9 | 0.8198 | 0.5746 | 0.7980 | 10.2996 |
| adamw | 3 | 0.8233 | 0.5884 | 0.7970 | 2.8537 |

One exploratory seed cannot establish consistent improvement or isolate the cause of any effect.

![Learning curves](../figures/ensol_adamw_finetuning_wd_0p01_learning_curves.png)
