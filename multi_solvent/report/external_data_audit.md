# Additional solubility data audit

This audit measures potential new chemical coverage from AqSolDB and the experimental solubility tables in SolProp. The existing BigSolDB split, labels, preprocessing and model checkpoints are unchanged. No additional training was started.

## Potential new chemical coverage

Counts below use conservative parent identities after fragment selection, neutralization, removal of stereochemistry and tautomer canonicalization. These keys screen overlap only; they do not justify assigning a salt's measured solubility to its neutral parent.

| Collection | Rows | New parent solutes before screening | New parent solutes after screening | New candidate rows | Explicit row temperatures in new candidates |
|---|---:|---:|---:|---:|---:|
| AqSolDB | 9,982 | 8,473 | 6,976 | 7,214 | 0 |
| AqSolDBc_mirror | 8,047 | 7,504 | 5,047 | 5,052 | 0 |
| SolProp_AqueousSolu | 11,804 | 9,349 | 8,237 | 9,629 | 0 |
| SolProp_CombiSolu-Exp | 4,953 | 32 | 26 | 492 | 416 |
| SolProp_CombiSolu-Exp-HighT | 1,306 | 35 | 4 | 44 | 44 |

The union of screened new parent solutes across the primary collections is **8,302**. AqSolDB and SolProp AqueousSolu share **6,918** of their screened new parent solutes; their counts must not be added. Across all audited collections, **12** screened new parent solutes have nonwater measurements. Only **27** have new candidate records with explicit per-row temperatures.

A candidate passes structural, label, overlap and selected quality checks; it is not an approved thermodynamic-solubility label. The screen requires a single-component carbon-containing solute without formal atomic charges or radicals and elements restricted to H, C, N, O, F, P, S, Cl, Br and I. This deliberately excludes some chemistry that the current implementation could technically encode.

## Overlap with the frozen benchmark

| Collection | Exact training overlaps | Exact validation overlaps | Exact test overlaps | Rows excluded by validation or test parent overlap |
|---|---:|---:|---:|---:|
| AqSolDB | 416 | 54 | 49 | 201 |
| AqSolDBc_mirror | 207 | 25 | 24 | 112 |
| SolProp_AqueousSolu | 458 | 55 | 52 | 189 |
| SolProp_CombiSolu-Exp | 66 | 8 | 6 | 614 |
| SolProp_CombiSolu-Exp-HighT | 24 | 6 | 1 | 167 |

Exact overlap counts are unique canonical solutes. Parent screening is more conservative and also catches many alternate salts, charge states, stereoisomers and tautomers. All validation/test parent matches are excluded from candidates, including any that also resemble training structures. Parent standardization is an operational matching rule and is not a complete chemical-equivalence guarantee.

## Label compatibility and data quality

**AqSolDB:** 9,982 curated aqueous entries with no per-row temperature, pH or solid-form fields in the downloaded table. The Solubility column is used as the target; calculated descriptors are not mistaken for measurements. G2 and G4 indicate disagreement among reported values and are excluded by this screen. G1 is a single observation, not evidence of high reliability. The curation code uses a prediction to choose between some competing observations, so group labels should not be interpreted as independent experimental validation. Do not silently assign all rows 298 K or treat apparent aqueous solubility as uniformly intrinsic solubility.

**SolProp AqueousSolu:** 11,804 rows. The collection README describes aqueous solubility at 298 K, but the file aggregates sources and does not supply a measurement temperature or pH per row. The 298 K value is retained as source-level metadata, explicitly marked as such. Screening requires aggregate SD ≤0.5 log units; singleton SD=0 does not establish zero uncertainty. Source strings show substantial reuse of AqSolDB/OChem and other collections; these are not 11,804 independent new measurements.

**SolProp CombiSolu:** the main table contains 4,953 rows and the HighT table 1,306. The experimental_logS [mol/L] field supplies experimental labels; model-prediction files and computed free energies are excluded. Rows with missing temperature units remain unknown. High-mole-fraction conversion warnings and density warnings fail the quality screen. Known pressures more than 20 kPa from 101.325 kPa, or unrecognized units on known pressures, are sent to review because the current model has no pressure input. This is an audit threshold, not a universal thermodynamic compatibility criterion. Even remaining molar conversions can differ from BigSolDB because of density and concentration conventions, especially outside dilute solution.

**AqSolDBc comparison:** a downstream FASTPROP benchmark mirror was also inspected as a quality reference. It uses curated structures and contains flags such as composition and identified errors, but is not treated as a new independent source or a verified copy of every field in the original 2024 release. Original provenance and ionization assumptions should be checked before using it for training.

## Potential repeated observations

- SolProp_CombiSolu-Exp: 3,179 rows match an existing solute, solvent and temperature rounded to 0.01 K; median absolute label difference 0.001 log units; 12 differ by more than 0.5 log units.
- SolProp_CombiSolu-Exp-HighT: 122 rows match an existing solute, solvent and temperature rounded to 0.01 K; median absolute label difference 0.002 log units; 0 differ by more than 0.5 log units.

Condition matches are duplicate candidates, not necessarily the same experiment. Differences may reflect pH, solid form, pressure, conversion methods or original source data. They should not be automatically relabeled or averaged. Records from overlapping papers must also be checked by provenance before a final training merge.

## Recommendation

The strongest additional experimental coverage is aqueous chemistry. It can support a separate aqueous auxiliary task or a carefully filtered pretraining stage while BigSolDB remains the target for general solvent and temperature prediction. Preserve missing-condition flags and remove protected solutes before training. Do not interpret a large union of aqueous molecules as an equivalent expansion of general multi-solvent coverage. Prioritize a small compatibility-controlled comparison before a large ensemble retraining. If the multi-solvent increment is small, CombiSolv-QM is a separate task-relevant transfer-learning option, not extra measured logS labels.

## Provenance and reproducibility

AqSolDB was downloaded from the authors' repository at the commit in aqsoldb_provenance.json because the Harvard Dataverse API returned HTTP 403. The full SolProp v1.2 archive was downloaded from Zenodo and its MD5 verified as 677d6f107df6fbd0e6d3963e32f06bdb. Selected experimental tables were independently read through ZIP members, which verifies member CRCs. Raw files, checksums, per-row exclusion flags and summaries are saved under data/external_audit.

- [AqSolDB authors repository](https://github.com/mcsorkun/AqSolDB)
- [SolProp primary dataset and documentation](https://zenodo.org/records/5970538)
- [Later aqueous solubility curation study](https://doi.org/10.1038/s41597-024-03105-6)
- [AqSolDBc benchmark mirror](https://github.com/JacksonBurns/fastprop_llompart)

[Machine readable summary](../evidence/data/external_audit/summary.json) · [Per-row audit flags](../evidence/data/external_audit/all_sources_audit.csv.gz)
