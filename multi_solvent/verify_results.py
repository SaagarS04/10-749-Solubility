"""Verify archived exports and recompute headline metrics without model weights."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def check(frame, truth, expected):
    error = frame.predicted_logS.to_numpy(float) - frame[truth].to_numpy(float)
    assert np.isfinite(error).all()
    actual = dict(count=len(error), rmse=float(np.sqrt(np.mean(error**2))),
                  mae=float(np.mean(np.abs(error))))
    for key in actual:
        assert math.isclose(actual[key], expected[key], abs_tol=1e-6), (key, actual, expected)
    return actual


def main():
    manifest = json.loads((ROOT/'evidence/integration_manifest.json').read_text())
    for entry in manifest['files']:
        data = (ROOT/entry['destination']).read_bytes()
        assert len(data) == entry['bytes'], entry['destination']
        assert hashlib.sha256(data).hexdigest() == entry['export_sha256'], entry['destination']
    base = ROOT/'evidence/artifacts/ensol_rmse_recovery'
    expected = json.loads((base/'ensemble_comparison.json').read_text())
    results = dict(verified_files=len(manifest['files']), internal={}, external={})
    reference = None
    for arm in ('baseline', 'aqueous', 'solvation'):
        frame = pd.read_csv(base/f'{arm}_ensemble_predictions.csv')
        assert frame.raw_row_id.is_unique
        if reference is not None:
            assert np.array_equal(frame.raw_row_id, reference.raw_row_id)
            assert np.allclose(frame.measured_logS, reference.measured_logS)
        reference = frame
        seeds = frame[[f'prediction_seed_{s}' for s in expected['seeds']]].mean(axis=1)
        assert np.allclose(seeds, frame.predicted_logS, atol=1e-6)
        results['internal'][arm] = check(frame, 'measured_logS', expected['arms'][arm]['ensemble'])
    base = ROOT/'evidence/artifacts/ensol_external_validation'
    scopes = json.loads((base/'metrics.json').read_text())['scopes']
    for arm in ('baseline', 'solvation'):
        frame = pd.read_csv(base/f'{arm}_ensemble_predictions.csv')
        assert len(frame) == 670 and frame.parent.nunique() == 511
        results['external'][arm] = check(frame, 'logS', scopes['All eligible external data'][arm])
        leeds = frame[frame.source.str.startswith('Leeds')]
        assert len(leeds) == 629 and leeds.parent.nunique() == 509
        results['external'][arm]['Leeds'] = check(leeds, 'logS', scopes['Leeds only'][arm])
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
