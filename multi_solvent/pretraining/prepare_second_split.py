"""Independent, parent-grouped BigSolDB split and rebuilt CombiSolv-QM exclusions."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from rdkit import RDLogger

from baseline.audit_external import identity
from baseline.prepare import create_split


SPLIT_SEED=3512


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_pair_mask(solutes,solvents,protected):
    return solutes.isin(protected)|solvents.isin(protected)


def main():
    root=Path(__file__).resolve().parents[1];out=root/'data/second_split';out.mkdir(exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    base_path=root/'data/processed/dataset.csv.gz'
    identities_path=root/'data/pretraining/solvation_pilot/molecule_identity_audit.csv.gz'
    archive=root/'data/external_audit/raw/SolProp_v1.2.zip'
    protocol={'split_seed':SPLIT_SEED,'split_unit':'conservative parent solute identity',
              'fractions':[.8,.1,.1],'auxiliary_split_seed':42,
              'source_sha256':{str(p.relative_to(root)):sha(p) for p in (base_path,identities_path,archive)},
              'note':'All original measured structures and labels retained. Parent keys only group and screen overlap. Second split is stricter than the original exact-SMILES split.'}
    p=out/'preparation_protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Preparation inputs changed')
    if (out/'manifest.json').exists():
        m=json.loads((out/'manifest.json').read_text())
        if any(sha(root/k)!=v for k,v in m['output_sha256'].items()):raise ValueError('Prepared second-split data changed')
        print('Reusing verified prepared second split',flush=True);return
    p.write_text(json.dumps(protocol,indent=2))
    checked=pd.read_csv(identities_path)
    known=dict(zip(checked.raw_smiles,checked.parent));known.update(dict(zip(checked.exact,checked.parent)))
    previous=pd.read_csv(root/'data/external_audit/all_sources_audit.csv.gz',usecols=['raw_smiles','exact','parent'])
    for row in previous.itertuples():
        if isinstance(row.parent,str):known[row.raw_smiles]=row.parent;known[row.exact]=row.parent
    frame=pd.read_csv(base_path);original_split=frame['split'].copy()
    mapping={s:known.get(s) if isinstance(known.get(s),str) else identity(s)['parent'] for s in frame.solute_smiles.unique()}
    if any(not isinstance(v,str) for v in mapping.values()):raise ValueError('Unresolved solute parent identity; manual resolution required')
    frame['solute_parent']=frame.solute_smiles.map(mapping)
    assignment=create_split(sorted(set(mapping.values())),SPLIT_SEED)
    frame['split']=frame.solute_parent.map(assignment)
    parents={part:set(frame.loc[frame.split.eq(part),'solute_parent']) for part in ('train','validation','test')}
    assert all(parents[a].isdisjoint(parents[b]) for a,b in [('train','validation'),('train','test'),('validation','test')])
    assert frame.groupby('solute_smiles').split.nunique().eq(1).all()
    frame.to_csv(out/'dataset.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    transition=pd.crosstab(original_split,frame.split).to_dict()
    print('Prepared independent BigSolDB parent split',frame.groupby('split').size().to_dict(),flush=True)
    if hashlib.md5(archive.read_bytes()).hexdigest()!='677d6f107df6fbd0e6d3963e32f06bdb':raise ValueError('Unexpected SolProp archive')
    with zipfile.ZipFile(archive) as z:
        with z.open('SolProp_v1.2/Data/CombiSolv-QM.txt') as f:aux=pd.read_csv(f)
    aux['source_row_id']=np.arange(len(aux))
    checked=checked.set_index('raw_smiles')
    checked['safe']=checked.exact.notna()&checked.parent.notna()&checked[['single_component','uncharged','supported_elements','no_radicals']].all(axis=1)
    for role in ('solute','solvent'):
        aux[role+'_smiles']=aux['smiles '+role].map(checked.exact)
        aux[role+'_parent']=aux['smiles '+role].map(checked.parent)
        aux[role+'_safe']=aux['smiles '+role].map(checked.safe).fillna(False)
    aux['dGsolv_kcal_mol']=pd.to_numeric(aux['dGsolv (298K) [kcal/mol]'],errors='coerce')
    valid=aux.solute_safe&aux.solvent_safe&np.isfinite(aux.dGsolv_kcal_mol)
    protected=parents['validation']|parents['test']
    heldout=protected_pair_mask(aux.solute_parent,aux.solvent_parent,protected)
    clean=aux.loc[valid&~heldout].drop_duplicates(['solute_smiles','solvent_smiles']).copy()
    eligible=sorted(set(clean.solute_parent)-set(clean.solvent_parent)-set(mapping.values()))
    rng=np.random.default_rng(42);rng.shuffle(eligible)
    n_validation=min(round(.1*clean.solute_parent.nunique()),len(eligible))
    auxiliary_validation=set(eligible[:n_validation])
    if not auxiliary_validation:raise ValueError('No auxiliary validation parents')
    clean['auxiliary_split']=np.where(clean.solute_parent.isin(auxiliary_validation),'validation','train')
    assert not protected_pair_mask(clean.solute_parent,clean.solvent_parent,protected).any()
    tr=clean.loc[clean.auxiliary_split.eq('train')];va=clean.loc[clean.auxiliary_split.eq('validation')]
    assert set(va.solute_parent).isdisjoint(set(tr.solute_parent)|set(tr.solvent_parent))
    columns=['source_row_id','solute_smiles','solvent_smiles','solute_parent','solvent_parent','dGsolv_kcal_mol','auxiliary_split']
    clean[columns].to_csv(out/'solvation_dataset.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    first_aux=pd.read_csv(root/'data/pretraining/solvation_pilot/dataset.csv.gz',usecols=['solute_parent','solvent_parent'])
    old_exposure=set(first_aux.solute_parent)|set(first_aux.solvent_parent)
    manifest={'split_seed':SPLIT_SEED,'split_unit':'parent solute','downstream_rows':len(frame),
              'downstream':{s:{'rows':int(frame.split.eq(s).sum()),'exact_solutes':int(frame.loc[frame.split.eq(s),'solute_smiles'].nunique()),'parent_solutes':len(parents[s])} for s in parents},
              'original_to_second_row_partition_counts':transition,
              'new_protected_parents_exposed_to_original_solvation':len(protected&old_exposure),
              'auxiliary_rows':len(clean),'auxiliary_split_rows':clean.auxiliary_split.value_counts().to_dict(),
              'auxiliary_train_parent_solutes':int(tr.solute_parent.nunique()),'auxiliary_validation_parent_solutes':len(auxiliary_validation),
              'invalid_auxiliary_rows':int((~valid).sum()),'protected_auxiliary_rows_excluded':int(heldout.sum()),
              'leakage_audit':{'downstream_parent_partitions_disjoint':True,'auxiliary_protected_overlap_either_role':0,'auxiliary_validation_vs_training_either_role_overlap':0},
              'output_sha256':{str(p.relative_to(root)):sha(p) for p in (out/'dataset.csv.gz',out/'solvation_dataset.csv.gz')},
              'limitation':'New random partition of existing data, not new experimental measurements. Two splits cannot establish universal performance.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':main()
