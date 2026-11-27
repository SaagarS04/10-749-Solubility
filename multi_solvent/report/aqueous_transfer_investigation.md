# Aqueous solubility transfer learning investigation

The most practical first use of the additional aqueous data is supervised pretraining of the solute encoder, followed by the same BigSolDB fine-tuning used for the descriptor–EnSol baseline. This is a feasible experiment, not an established improvement. The external labels remain a separate empirical aqueous task because their row-level temperatures, pH and solid forms are incomplete.

## Prepared pilot data

SolProp v1.2 AqueousSolu provides the primary source. The earlier audit found 9,629 screened candidate records representing 8,237 new conservative parent identities. These parents are absent from every BigSolDB split, including training, validation and test. AqSolDB is used as a consistency check rather than another training source: 7,135 exact-structure matches have a median absolute difference of 0.0021 log units, reflecting substantial shared underlying data.

Four candidate records differ by more than 0.5 log units between these collections. Seven imply more than 3,000 grams per litre when the reported molar concentration is multiplied by molecular weight. All 11 are quarantined for review rather than declared erroneous automatically. The concentration threshold is a screening heuristic, not a universal density bound. One conspicuous example is a hydrocarbon assigned logS 6.4, implying about 2.5 million mol/L.

After review exclusions, the pilot selects one actual source record for each remaining parent: it prefers more distinct reported values, then lower aggregate standard deviation, then source ID. It preserves the selected molecule's exact structure and label; it never assigns an averaged parent label across salts, protonation states or stereoisomers.

| Auxiliary subset | Solutes and records |
|---|---:|
| Training | 7,405 |
| Validation | 823 |
| Total | 8,228 |

The split uses seed 42 and groups by conservative parent. Only 733 selected records have multiple distinct reported values; most are singletons. Distinct values do not necessarily represent independent experimental replicates, and agreement between reused collections is not independent confirmation. Formal neutrality in SMILES does not establish the predominant ionization state in an experiment with unknown pH.

The collection describes nominal 298 K aqueous data, but the prepared table marks actual row temperature and pH as unknown. No auxiliary example receives a fabricated temperature measurement. These records have not been inserted into the BigSolDB training table.

## Compatible model design

The auxiliary model uses the existing EnSol solute atom embedding and full AttentiveFP encoder, including graph readout. A small 256 to 128 to 1 head predicts aqueous logS. Huber loss with a one-log-unit transition reduces the influence of large residuals relative to squared error. This head predicts a scalar and is independent of the downstream Gaussian mixture head.

The proposed workflow initializes the downstream descriptor–EnSol model exactly as in the seed-42 baseline, copies its solute modules into the auxiliary model, and pretrains those modules on the auxiliary training subset. It then transfers only the learned solute embedding and encoder back. The auxiliary head is discarded. Solvent encoding, cross-attention, temperature FiLM, descriptor branches and the mixture head retain their original initialization. Descriptor preprocessing for BigSolDB remains unchanged, and additional Mordred calculations are not needed for this encoder-only experiment.

This auxiliary model does not learn solvent-general interactions. It learns structural patterns related to empirical aqueous solubility, which can include both hydration and solid-state effects. The downstream model still learns the solvent and temperature dependence from BigSolDB. Another limitation is that auxiliary AttentiveFP sees unconditioned atom embeddings, whereas the original downstream architecture applies cross-attention first. Transfer benefit must therefore be measured rather than assumed.

## Minimal comparison to run

1. Pretrain the auxiliary model for at most 20 epochs with Adam at 1e-4 and batch size 32. Select by auxiliary validation RMSE, with early stopping after five unimproved epochs.
2. Transfer only the full solute embedding and encoder, then reset the optimizer and fine-tune the whole descriptor–EnSol model for the existing 30-epoch BigSolDB budget. Keep learning rate, batch size, data split, descriptor scaling, loss and validation-Spearman checkpoint selection unchanged.
3. Compare downstream validation RMSE, MAE and Spearman with the completed seed-42 model trained without this pretraining. Auxiliary validation accuracy alone is not the success criterion. Leave the main test set unevaluated during this pilot.
4. If downstream validation improves, repeat the comparison across seeds before drawing a general conclusion or training another ensemble.

Sequential pretraining avoids introducing a joint-task loss weight and batch-mixing schedule in the first experiment. Joint auxiliary training could be considered later if useful representations are forgotten during fine-tuning. The initial comparison changes the supervised pretraining stage, not the downstream architecture or optimizer.

## Feasibility checks

A gradient and parameter-transfer check passed: all auxiliary parameters receive gradients, transferred solute weights change after an update, and every non-solute downstream tensor remains identical. Dataset checks confirm unique parent representatives, disjoint auxiliary splits and exclusion of protected BigSolDB parents.

Ten scratch-model training batches on 320 randomly sampled real candidates took approximately 0.245 seconds using six CPU threads. The extrapolated training-only auxiliary epoch is about 5.7 seconds, excluding full data preparation, validation and checkpoint overhead. This small benchmark is approximate and is not a trained-model result; no checkpoint was saved. Auxiliary pretraining should be inexpensive relative to the roughly three-hour downstream fine-tuning run.

No complete pretraining or downstream comparison has been run. The current artifacts establish data preparation and implementation feasibility, not improved solubility prediction.

## Files and sources

- [Prepared auxiliary dataset](../evidence/data/pretraining/aqueous_pilot/dataset.csv.gz)
- [Selection and split manifest](../evidence/data/pretraining/aqueous_pilot/manifest.json)
- [Quarantined records](../evidence/data/pretraining/aqueous_pilot/quarantined_records.csv)
- [Feasibility measurements](../evidence/data/pretraining/aqueous_pilot/feasibility.json)
- [Full external data audit](external_data_audit.md)
- [SolProp primary dataset and README](https://zenodo.org/records/5970538)

Related work demonstrated computational-to-experimental transfer for solvation free energies, which supports studying relevant supervised transfer but does not establish that this particular aqueous-to-general-solubility transfer will work: [Vermeire and Green](https://arxiv.org/abs/2012.11730).
