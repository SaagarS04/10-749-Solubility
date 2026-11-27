"""Freeze a model-independent, parent-disjoint external evaluation subset."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from baseline.audit_external import identity


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root=Path(__file__).resolve().parents[1]
    output=root/'data/external_validation';output.mkdir(exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    previous=pd.read_csv(root/'data/external_audit/all_sources_audit.csv.gz',low_memory=False)
    molecular=pd.read_csv(root/'data/pretraining/solvation_pilot/molecule_identity_audit.csv.gz')
    known={}
    for frame in (previous,molecular):
        for row in frame.to_dict('records'):
            if isinstance(row.get('exact'),str) and isinstance(row.get('parent'),str):
                known[row['raw_smiles']]=row;known[row['exact']]=row
    def info(smiles):
        if smiles not in known:known[smiles]=identity(smiles)
        return known[smiles]
    base=pd.read_csv(root/'data/processed/dataset.csv.gz')
    auxiliary=pd.read_csv(root/'data/pretraining/aqueous_pilot/dataset.csv.gz')
    solvation=pd.read_csv(root/'data/pretraining/solvation_pilot/dataset.csv.gz')
    exposure={
        'bigsoldb_any_split':{info(s)['parent'] for s in set(base.solute_smiles)|set(base.solvent_smiles)},
        'aqueous_auxiliary_train_or_validation':set(auxiliary.parent)|{info(s)['parent'] for s in auxiliary.solvent_smiles.unique()},
        'solvation_auxiliary_either_role_train_or_validation':set(solvation.solute_parent)|set(solvation.solvent_parent)}
    # Other project test predictions must resolve to the same known benchmark.
    ids=set(base.raw_row_id)
    earlier_evaluations=[]
    for path in (root/'artifacts').rglob('*test_predictions.csv'):
        f=pd.read_csv(path,usecols=lambda c:c in ('raw_row_id','solute_smiles'))
        if 'raw_row_id' in f and not set(f.raw_row_id).issubset(ids):
            raise ValueError(f'Unexpected earlier evaluation row IDs: {path}')
        if 'solute_smiles' in f:exposure['bigsoldb_any_split'].update(info(s)['parent'] for s in f.solute_smiles.unique())
        earlier_evaluations.append(str(path.relative_to(root)))
    inputs=[root/'data/processed/dataset.csv.gz',root/'data/pretraining/aqueous_pilot/dataset.csv.gz',
            root/'data/pretraining/solvation_pilot/dataset.csv.gz',root/'data/external_audit/all_sources_audit.csv.gz']
    for arm in ('solvation','baseline'):
        for seed in (42,43,44):inputs.append(root/f'artifacts/ensol_rmse_recovery/{arm}/seed_{seed}/ensol_seed_{seed}_best.pt')
    protocol={'models_frozen':True,'model_arms':['solvation','baseline'],'seeds':[42,43,44],
              'ensemble':'Equal weights; all three fixed members',
              'identity':'Same fragment-parent, neutralized, stereo-free canonical tautomer used in previous audits; screening only',
              'exclusions':list(exposure),'prior_evaluation_files':earlier_evaluations,
              'temperature_policy':'Primary score requires explicit per-row temperature. Leeds organic temperatures converted Celsius to Kelvin following pinned FASTSOLV author loader. Water Leeds units not independently verified and excluded from primary evaluation.',
              'duplicates':'One exact solute/solvent/temperature/label record; differing labels at identical conditions excluded as ambiguous; provenance retained',
              'minimum_primary_subset':{'distinct_parent_solutes':10,'rows':30},
              'metrics':['Row-weighted RMSE and MAE','Solute-balanced RMSE and MAE','Per-solvent metrics'],
              'input_sha256':{str(p.relative_to(root)):sha(p) for p in inputs}}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    frames=[]
    for source,g in previous.groupby('source'):
        f=g.copy();f['condition_eligible']=f.explicit_row_temperature
        frames.append(f)
    for solvent,smiles in [('acetone','CC(C)=O'),('benzene','c1ccccc1'),('ethanol','CCO'),('water','O')]:
        path=output/f'raw/leeds_{solvent}.csv';raw=pd.read_csv(path)
        smiles_column='SMILES' if 'SMILES' in raw else 'Smiles'
        records=[]
        for row_id,row in raw.iterrows():
            s=info(row[smiles_column]);temperature=pd.to_numeric(row['T'],errors='coerce')
            safe=all(s.get(k,False) for k in ('single_component','uncharged','supported_elements','no_radicals'))
            mol_organic=s.get('organic')
            if mol_organic is None:
                from rdkit import Chem
                mol=Chem.MolFromSmiles(s['exact']) if s['exact'] else None
                mol_organic=mol is not None and any(a.GetAtomicNum()==6 for a in mol.GetAtoms())
            records.append({'source':f'Leeds_{solvent}','source_id':str(row_id),'raw_smiles':row[smiles_column],
                            'exact':s['exact'],'parent':s['parent'],'canonical_solvent':smiles,
                            'logS':pd.to_numeric(row['LogS'],errors='coerce'),
                            'temperature_K':temperature+273.15 if solvent!='water' else np.nan,
                            'condition_eligible':bool(np.isfinite(temperature) and solvent!='water'),
                            'candidate':bool(safe and mol_organic),'reference':row.get('Source',''),
                            'temperature_metadata':'Celsius converted to Kelvin using author FASTSOLV loader' if solvent!='water' else 'Not eligible: temperature units not verified',
                            'source_temperature_assumption':False})
        frames.append(pd.DataFrame(records));inputs.append(path)
        print(f'Checked Leeds {solvent}: {len(records)} rows',flush=True)
    result=pd.concat(frames,ignore_index=True)
    for label,parents in exposure.items():result['overlap_'+label]=result.parent.isin(parents)
    overlap_columns=['overlap_'+k for k in exposure]
    result['any_exposure_overlap']=result[overlap_columns].any(axis=1)
    result['valid_label']=np.isfinite(result.logS)
    result['unseen_compatible']=result.candidate.fillna(False) & result.parent.notna() & result.exact.notna() & result.valid_label & ~result.any_exposure_overlap
    result['primary_eligible']=result.unseen_compatible & result.condition_eligible.fillna(False) & result.temperature_K.between(200,500)
    result['row_id']=np.arange(len(result))
    result.to_csv(output/'all_rows_overlap_audit.csv.gz',index=False)
    selected=result.loc[result.primary_eligible].copy()
    keys=['exact','canonical_solvent','temperature_K']
    if len(selected):
        conflicts=selected.groupby(keys).logS.transform('nunique').gt(1)
        conflicting_rows=int(conflicts.sum());selected=selected.loc[~conflicts].copy()
        selected=selected.drop_duplicates(keys+['logS'])
    else:conflicting_rows=0
    selected=selected.drop(columns=['solvent_smiles'],errors='ignore')
    selected=selected.rename(columns={'exact':'solute_smiles','canonical_solvent':'solvent_smiles',
                                     'temperature_K':'temperature','row_id':'raw_row_id'})
    selected.to_csv(output/'clean_evaluation_subset.csv.gz',index=False)
    summary={'sources':{},'selected_rows':len(selected),'selected_parent_solutes':int(selected.parent.nunique()),
             'selected_solvents':int(selected.solvent_smiles.nunique()),'conflicting_condition_rows_excluded':conflicting_rows,
             'eligible_for_primary_evaluation':len(selected)>=30 and selected.parent.nunique()>=10,
             'exposure_set_parent_counts':{k:len(v) for k,v in exposure.items()},
             'scope_note':'GDB17 pretraining is not an ancestor of either frozen model and is not an exclusion set. Auxiliary validation exposure is conservatively excluded even if unused by a particular arm. Earlier source audits are label exposure through curation, so previously inspected collections are not pristine blind tests.',
             'test_prediction_started':False}
    for source,g in result.groupby('source'):
        clean=g.loc[g.unseen_compatible];primary=g.loc[g.primary_eligible]
        summary['sources'][source]={'rows':len(g),'screened_unseen_rows':len(clean),'screened_unseen_parent_solutes':int(clean.parent.nunique()),
            'primary_rows_before_deduplication':len(primary),'primary_parent_solutes':int(primary.parent.nunique()),
            'overlap_rows':{k:int(g['overlap_'+k].sum()) for k in exposure}}
    protocol['input_sha256'].update({str(p.relative_to(root)):sha(p) for p in inputs})
    protocol['subset_sha256']=sha(output/'clean_evaluation_subset.csv.gz')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (output/'audit_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
