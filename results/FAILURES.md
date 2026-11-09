# Failures, skips and fallbacks

Anything the plan asked for that did not run, failed, or ran in a reduced form. Nothing is listed as
done unless its outputs exist under `results/`.

| Stage | Item | Status | Detail |
|---|---|---|---|
| 0 | Dataverse API cross-check of AqSolDB | done after fix | Dataverse returns 403 to User-Agents containing `python-urllib`; fixed by a plain UA. |
| 0 | Team result manifests | 4 of 19 cannot be verified | They fingerprint an uncommitted `nannoolal_method.py`; the committed file reproduces the team's predictions exactly (Stage 3 gate), so no functional impact. 6 further manifests reference large files the team gitignores (UNIFAC-transfer runs). |
| 1 | `tests/test_cohort.py` label bound | relaxed | [-13, 3] -> [-13.5, 3] for the team's AqSolDB label of dechlorane plus (-13.17); labels are not altered. |
| 4 | MolFormer extraction | 1 of 9,084 molecules truncated | the 164-heavy-atom outlier exceeds MolFormer's 202-token limit; its pooled vector covers the first 202 tokens. |
| 3 | rdkit version change | no impact, re-run | installing chemprop downgraded rdkit 2026.09.1 -> 2026.03.6. Cohort, scaffolds, descriptors, splits and the GC gate were rebuilt under 2026.03.6 and are identical; the CPU baselines were regenerated under it. All pinned versions in requirements.txt are the ones that produced the final results. |
| 7 | `learning_curves.py` | crashed on import, fixed | numba imports the `coverage` package, but Python puts the script's own directory first on `sys.path`, so our `src/solu/analysis/coverage.py` shadowed it (`AttributeError: module 'coverage' has no attribute 'types'`). Renamed to `gc_coverage.py`; rerun succeeded; no results affected. |
