"""Generate only external descriptors, checking against the original feature cache."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'artifacts/external_descriptor_runtime'))
    os.environ['MORDRED_NUM_PROC']='4'
    from fastprop.defaults import ALL_2D
    from fastprop.descriptors import get_descriptors
    from rdkit import Chem
    from importlib.metadata import version
    output=root/'data/external_validation'
    summary=json.loads((output/'audit_summary.json').read_text())
    if not summary['eligible_for_primary_evaluation']:raise ValueError('External subset is too small')
    frozen=pd.read_csv(root/'data/processed/mordred_2d.csv')
    if list(frozen.columns[1:])!=list(ALL_2D):raise ValueError('Descriptor names or order differ')
    frame=pd.read_csv(output/'clean_evaluation_subset.csv.gz')
    required=set(frame.solute_smiles)|set(frame.solvent_smiles)
    new=sorted(required-set(frozen.smiles))
    reference_smiles=sorted(set(frozen.smiles.iloc[np.linspace(0,len(frozen)-1,20,dtype=int)]))
    reference=get_descriptors(False,ALL_2D,[Chem.MolFromSmiles(s) for s in reference_smiles])
    recorded=frozen.set_index('smiles').loc[reference_smiles].to_numpy(dtype=float)
    recomputed=reference.to_numpy(dtype=float)
    finite=np.isfinite(recorded)
    if not np.array_equal(finite,np.isfinite(recomputed)) or not np.allclose(recorded[finite],recomputed[finite],rtol=1e-6,atol=1e-6):
        np.savez_compressed(output/'descriptor_compatibility_failure.npz',recorded=recorded,recomputed=recomputed)
        raise ValueError('Descriptor implementation does not reproduce the original feature cache')
    audit={'passed':True,'reference_molecules':reference_smiles,'finite_mask_matches':True,
           'max_absolute_reference_difference':float(np.abs(recorded[finite]-recomputed[finite]).max()),
           'tolerances':{'rtol':1e-6,'atol':1e-6},'new_molecules':len(new),
           'versions':{name:version(name) for name in ('fastprop','mordredcommunity','rdkit','numpy')}}
    (output/'descriptor_compatibility.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit),flush=True)
    calculated=get_descriptors(False,ALL_2D,[Chem.MolFromSmiles(s) for s in new])
    calculated.insert(0,'smiles',new)
    full=pd.concat([frozen,calculated],ignore_index=True)
    if full.smiles.duplicated().any():raise ValueError('Repeated descriptor keys')
    full.to_csv(output/'mordred_2d.csv',index=False)
    (output/'descriptor_cache_sha256.txt').write_text(hashlib.sha256((output/'mordred_2d.csv').read_bytes()).hexdigest()+'\n')
    print(f'Saved descriptors for {len(new)} new molecules; original cached descriptors retained',flush=True)


if __name__=='__main__':main()
