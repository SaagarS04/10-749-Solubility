# Integration checks — 2026-11-27

- `python verify_results.py`: passed; 451 exported files matched recorded SHA-256 hashes. Internal three-seed ensemble means, shared row IDs, counts, RMSE and MAE reproduced from committed predictions. Combined external and Leeds-only counts, parent counts, RMSE and MAE also reproduced (tolerance 1e-6).
- Multi-solvent `python -m pytest tests/ -q`: **51 passed**, 3 warnings (PyG deprecation and undefined correlations for intentionally constant fixture inputs).
- Existing root `tests/test_metrics.py tests/test_pipeline_meta.py`: **10 passed**.
- No training was launched and no saved model scores were changed.
- Full root extraction/LoRA tests were not run: `src/solu/latents/` is absent in the shared source, and the root GPU environment was not installed. This checkout issue is documented in `docs/implementation_comparison.md`.
- Raw data, downloaded dependencies, environments and checkpoint weights were excluded. The export manifest hashes the historical snapshot files; newly written integration documentation and verifier are versioned by Git separately.
