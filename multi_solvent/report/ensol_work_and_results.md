# EnSol Baseline: Implementation and Results

## 1. Objective

The purpose of this work was to establish a graph-neural-network baseline for predicting molecular solubility from a solute, a solvent, and temperature. We selected EnSol because it represents both molecules as graphs, explicitly models their interaction, incorporates temperature as an environmental condition, and produces a probability distribution rather than only a point estimate. This makes EnSol a useful comparison with our existing FASTSOLV baseline, which uses fixed molecular descriptors and a multilayer perceptron.

Our goal was not to reproduce every experiment in the EnSol paper. Instead, we implemented the paper's principal architecture and trained it on the same processed BigSolDB v2.2 data and frozen split used for FASTSOLV. This provides a controlled comparison in which both models are evaluated on exactly the same test measurements.

## 2. Scope and Plan

We kept the initial baseline deliberately focused:

1. Examine the EnSol paper and official code to identify the adopted model architecture and training settings.
2. Implement the core EnSol model while reusing the existing BigSolDB v2.2 data-cleaning and splitting pipeline.
3. Add focused tests for molecular features, temperature conditioning, the probabilistic output, and gradient propagation.
4. Train three independently initialized models, select each seed's best checkpoint using validation performance, and evaluate each on the frozen test set.
5. Compare the result with the existing FASTSOLV baseline on identical rows.

External SolProp and Leeds evaluation, transfer learning, ablation studies, and a prediction ensemble were excluded from this first baseline. These experiments are valuable for a paper-level reproduction but are not necessary to determine whether the graph architecture trains successfully and provides a competitive starting point for our project.

## 3. EnSol Architecture

EnSol predicts

`(solute graph, solvent graph, temperature) -> distribution over log10 solubility in mol/L`.

### 3.1 Molecular representations

The solute and solvent are converted from SMILES strings into molecular graphs. Atoms become nodes and bonds become edges. We followed the official EnSol feature representation, using 12 atom features and 6 bond features. The atom representation includes information such as atomic identity, electronegativity, van der Waals radius, formal charge, aromaticity, hydrogen count, valence, donor and acceptor status, and hybridization. Bond features indicate bond type, conjugation, and ring membership.

The model uses separate AttentiveFP graph encoders for the two molecular roles. The solute encoder has two message-passing layers and two recurrent timesteps, while the solvent encoder has one layer and one timestep. Both produce 256-dimensional learned representations. Keeping the encoders separate allows the same chemical structure to be interpreted differently depending on whether it is acting as the dissolved compound or the solvent environment.

### 3.2 Solute--solvent interaction

Before graph pooling, a four-head bidirectional cross-attention module exchanges information between solute and solvent atoms. Solute nodes attend to solvent nodes, and solvent nodes attend to solute nodes. Consequently, the learned representation of a solute is conditional on the solvent with which it is paired, rather than being a fixed solute fingerprint. This interaction mechanism is one of the main conceptual differences between EnSol and descriptor-based models such as FASTSOLV.

### 3.3 Temperature conditioning

Temperature is standardized using the mean and standard deviation of the training temperatures. The standardized value is expanded using ten radial basis functions whose centers are determined from training-set temperature quantiles. Separate underflow and overflow features represent temperatures below or above the usual training range.

The resulting temperature embedding modulates the solvent representation through feature-wise linear modulation, or FiLM. FiLM learns a temperature-dependent scale and offset for every solvent-embedding dimension. Temperature therefore modifies the learned solvent environment instead of being appended as an isolated scalar near the end of the network.

### 3.4 Probabilistic prediction

The combined solute and temperature-conditioned solvent representation is passed to a three-component Gaussian mixture-density head. For each input, the network predicts three means, three standard deviations, and three mixture probabilities. Training minimizes the negative log likelihood of the observed logS value under this mixture.

The reported point prediction is the expected value of the mixture. We also save its total predictive variance, which provides an uncertainty-related output for every prediction. The current experiment evaluates the point predictions; a separate calibration analysis would be required before treating the variance as a quantitatively calibrated confidence estimate.

For numerical stability, the likelihood was calculated using a log-sum-exp formulation and the predicted log standard deviations were bounded before exponentiation. These changes preserve the intended objective while preventing floating-point overflow.

## 4. Dataset and Experimental Design

The model was trained using the previously cleaned BigSolDB v2.2 dataset. Every retained row contains a valid solute SMILES, solvent SMILES, temperature, and finite molar log-solubility target. We reused the frozen 80/10/10 split over unique solutes:

| Partition | Number of measurements |
|---|---:|
| Training | 98,294 |
| Validation | 12,650 |
| Test | 11,305 |

No solute occurs in more than one partition. Solvents are allowed to recur because the intended generalization test is prediction for unseen solutes in known or overlapping solvent environments. The test set contains 162 solutes that are absent from both training and validation.

Reusing the existing split is important: any difference between EnSol and FASTSOLV cannot be attributed to different test rows or an easier random partition.

## 5. Training and Verification

The network contains 3,535,881 trainable parameters. We used the principal optimization settings from the EnSol implementation:

| Setting | Value |
|---|---:|
| Random seeds | 42, 43, and 44 |
| Batch size | 32 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Maximum epochs | 10 |
| Model-selection metric | Validation Spearman correlation |
| Hardware | CPU |

Each seed was trained independently. The highest validation Spearman correlation occurred at epoch 8 for seed 42 and epoch 4 for seeds 43 and 44. Epoch-level checkpoints include the optimizer state and training history, allowing an interrupted run to continue from the next epoch. The three-seed summary reports the arithmetic mean and sample standard deviation of the three independently selected models; it is not an ensemble prediction.

We added tests covering molecular graph dimensions, graph batching, temperature encoding outside the central training range, valid mixture probabilities, positive mixture standard deviations, finite likelihood values, predictive moments, and backpropagation. All seven project tests, including the existing FASTSOLV tests, pass. The final prediction file contains all 11,305 expected test rows and no missing values.

## 6. Results

### 6.1 EnSol performance

| Metric | Seed 42 | Seed 43 | Seed 44 | Mean ± standard deviation |
|---|---:|---:|---:|---:|
| RMSE | 0.8374 | 0.8897 | 0.9209 | **0.8827 ± 0.0422** |
| MAE | 0.6429 | 0.6837 | 0.7100 | **0.6788 ± 0.0338** |
| R² | 0.5083 | 0.4449 | 0.4053 | **0.4528 ± 0.0519** |
| Pearson correlation | 0.7407 | 0.7018 | 0.6969 | **0.7131 ± 0.0240** |
| Spearman correlation | 0.7311 | 0.7058 | 0.6774 | **0.7048 ± 0.0268** |
| Predictions within 0.7 logS | 65.74% | 61.44% | 59.36% | **62.18% ± 3.25%** |
| Predictions within 1.0 logS | 78.83% | 75.21% | 77.46% | **77.17% ± 1.83%** |

The training-target-mean predictor has an RMSE of 1.2028 and an MAE of 0.9487 on the same test set. EnSol therefore learns substantial predictive information from molecular structure, molecular interactions, and temperature. Across seeds, it explains approximately 45% of the variance in the held-out measurements on average. The RMSE range from 0.8374 to 0.9209 also shows that random initialization and batch order have a material effect on this model.

![Measured and predicted test solubility for the EnSol baseline](../outputs/ensol_baseline_parity.png)

The parity plot shows a clear positive relationship between measured and predicted solubility. Predictions are more compressed than the measurements at the extremes, indicating regression toward the center of the training distribution. This is a likely source of the remaining RMSE, especially for very low-solubility compounds.

### 6.2 Controlled comparison with FASTSOLV

| Model | RMSE ↓ | MAE ↓ | R² ↑ | Pearson ↑ | Spearman ↑ | Within 0.7 | Within 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training-mean predictor | 1.2028 | 0.9487 | -0.0144 | -- | -- | 45.00% | 59.83% |
| EnSol, three-seed mean | 0.8827 | 0.6788 | 0.4528 | 0.7131 | 0.7048 | 62.18% | 77.17% |
| FASTSOLV, best single member | 0.7810 | 0.6191 | 0.5723 | 0.7840 | 0.7634 | -- | -- |
| FASTSOLV, four-member ensemble | 0.7805 | 0.6178 | 0.5728 | 0.7850 | 0.7637 | 63.89% | 81.22% |

On this internal split, EnSol does not outperform FASTSOLV. Relative to the four-member FASTSOLV ensemble, the three-seed EnSol mean RMSE is 0.1022 logS higher and its mean Spearman correlation is 0.0590 lower. FASTSOLV also has better mean MAE, R², Pearson correlation, and both threshold-accuracy measures. Seed 42 alone placed slightly more predictions within 0.7 logS than FASTSOLV, but that advantage did not persist across seeds.

The FASTSOLV headline is a four-member prediction ensemble, whereas the EnSol headline is the mean performance of three separate models, as in the EnSol paper. The best individual FASTSOLV member also has a lower RMSE than all three EnSol seeds, so the difference cannot be explained entirely by ensembling.

## 7. Relationship to the Published EnSol Results

The EnSol paper trained on BigSolDB using solute-level splitting and evaluated on filtered external SolProp and Leeds benchmarks. Across three seeds, the paper reports SolProp RMSE of 0.824 ± 0.032 and Spearman correlation of 0.876 ± 0.005. On Leeds, it reports RMSE of 0.944 ± 0.017 and Spearman correlation of approximately 0.602.

Those values should not be compared directly with our 0.8827 ± 0.0422 internal-test RMSE. Dataset composition, overlap filtering, temperature distribution, and chemical-domain difficulty all affect the score. Our experiment answers a narrower question: how does an EnSol-style GNN compare with our FASTSOLV baseline when both are trained and tested on the same BigSolDB v2.2 split? Under that controlled protocol, FASTSOLV currently performs better.

This result does not invalidate the EnSol design or contradict the paper. The paper's strongest advantage appears on external SolProp generalization and solvent ranking. Reproducing that claim would require the exact SolProp and Leeds filtering procedure and three independent EnSol training seeds.

## 8. Conclusions and Recommended Next Steps

We successfully established a working graph-based, environment-aware solubility baseline. The implementation captures the central EnSol ideas: separate molecular encoders, explicit solute--solvent cross-attention, temperature-conditioned solvent features, and probabilistic output. It trains reliably, produces complete predictions, and substantially outperforms a constant baseline.

For the current BigSolDB v2.2 solute-disjoint test set, however, the descriptor-based FASTSOLV model remains the stronger predictor. The EnSol result should therefore serve as a meaningful GNN baseline rather than a replacement for FASTSOLV at this stage.

The three-seed experiment is now complete and shows nontrivial run-to-run variability. If a closer paper reproduction is needed, the next priority should be evaluation on the paper's filtered SolProp and Leeds sets. If the objective is instead to develop a new model, this baseline is now sufficiently established to freeze; further extensions should be chosen from the team's actual research question rather than added automatically. Transfer learning, extensive ablations, and uncertainty calibration can wait until that question is defined.

## References

1. T. Nguyen et al., *EnSol: an environment-aware graph neural network for molecular solubility prediction*, arXiv:2609.21151, 2026. https://arxiv.org/abs/2609.21151
2. Official EnSol implementation. https://github.com/thaonguyen217/EnSol
3. L. Krasnov et al., *BigSolDB 2.0, dataset of solubility values for organic compounds in different solvents at various temperatures*, Scientific Data, 2025.

