"""Evaluate frozen RMSE-selected ensembles on a pre-frozen external subset."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from ensol.hybrid import DescriptorEnSol, attach_descriptors
from ensol.train import build_graph_cache, SolubilityPairs, collate, evaluate, metrics
from ensol.run_hybrid_ensemble import write_json, combine_predictions


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped_scores(frame, prediction):
    scores=metrics(frame.logS.to_numpy(),np.asarray(prediction))
    errors=pd.DataFrame({'parent':frame.parent.to_numpy(),'square':(frame.logS.to_numpy()-prediction)**2,
                         'absolute':np.abs(frame.logS.to_numpy()-prediction)})
    means=errors.groupby('parent')[['square','absolute']].mean()
    scores['parent_solutes']=len(means)
    scores['solute_balanced_rmse']=float(np.sqrt(means.square.mean()))
    scores['solute_balanced_mae']=float(means.absolute.mean())
    return scores


def paired_bootstrap(frame, baseline, solvation, samples=2000):
    errors=pd.DataFrame({'parent':frame.parent.to_numpy(),'count':1,
                         'base_square':(frame.logS.to_numpy()-baseline)**2,
                         'solv_square':(frame.logS.to_numpy()-solvation)**2})
    clusters=errors.groupby('parent').sum().to_numpy()
    rng=np.random.default_rng(20261126);differences=[]
    for _ in range(samples):
        total=clusters[rng.integers(0,len(clusters),size=len(clusters))].sum(axis=0)
        differences.append(np.sqrt(total[2]/total[0])-np.sqrt(total[1]/total[0]))
    return {'quantity':'Solvation minus baseline row-weighted RMSE',
            'parent_cluster_bootstrap_samples':samples,'seed':20261126,
            'percentile_95_interval':np.quantile(differences,[.025,.975]).tolist(),
            'caution':'Conditional on frozen models and these solutes; not training-seed or source-study uncertainty'}


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    inputs=root/'data/external_validation';output=root/'artifacts/ensol_external_validation';output.mkdir(exist_ok=True)
    protocol=json.loads((inputs/'protocol.json').read_text())
    summary=json.loads((inputs/'audit_summary.json').read_text())
    if not summary['eligible_for_primary_evaluation']:raise ValueError('Insufficient external data')
    for path,digest in protocol['input_sha256'].items():
        if sha(root/path)!=digest:raise ValueError(f'Frozen input changed: {path}')
    if sha(inputs/'clean_evaluation_subset.csv.gz')!=protocol['subset_sha256']:raise ValueError('External subset changed')
    if not json.loads((inputs/'descriptor_compatibility.json').read_text())['passed']:raise ValueError('Descriptor compatibility not established')
    frozen={'external_protocol_sha256':sha(inputs/'protocol.json'),'subset_sha256':protocol['subset_sha256'],
            'descriptor_cache_sha256':sha(inputs/'mordred_2d.csv'),'seeds':[42,43,44],
            'arms':['baseline','solvation'],'no_training':True,'batch_size':32,
            'paired_uncertainty':'2000 parent-cluster bootstrap resamples; seed 20261126'}
    p=output/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=frozen:raise ValueError('External evaluation configuration changed')
    write_json(p,frozen)
    status={'stage':'preparing','pid':os.getpid(),'completed_members':[]}
    write_json(output/'experiment_status.json',status)
    base=pd.read_csv(root/'data/processed/dataset.csv.gz')
    frame=pd.read_csv(inputs/'clean_evaluation_subset.csv.gz')
    fixture=base.loc[base.split.eq('test')].iloc[:64].copy()
    cache=build_graph_cache(pd.concat([frame,fixture],ignore_index=True))
    torch.set_num_threads(6)
    def loader(rows):return DataLoader(SolubilityPairs(rows,np.arange(len(rows)),cache),batch_size=32,shuffle=False,collate_fn=collate,num_workers=0)
    predictions={};members={};reproduction=[]
    try:
        for arm in ('baseline','solvation'):
            predictions[arm]=[];members[arm]=[]
            for seed in (42,43,44):
                directory=root/f'artifacts/ensol_rmse_recovery/{arm}/seed_{seed}'
                scaler=directory/'descriptor_scalers.npz';scaler_hash=sha(scaler)
                attach_descriptors(base,cache,inputs/'mordred_2d.csv',scaler)
                if sha(scaler)!=scaler_hash:raise ValueError('Frozen scaler was modified')
                model=DescriptorEnSol(base.loc[base.split.eq('train'),'temperature'].to_numpy(dtype=np.float32))
                checkpoint=torch.load(directory/f'ensol_seed_{seed}_best.pt',map_location='cpu',weights_only=False)
                model.load_state_dict(checkpoint['model_state'],strict=True);del checkpoint
                status.update(stage='checking_saved_predictions',arm=arm,seed=seed);write_json(output/'experiment_status.json',status)
                _,_,fixture_prediction,_,ids=evaluate(model,loader(fixture),torch.device('cpu'))
                previous=pd.read_csv(directory/f'ensol_seed_{seed}_test_predictions.csv').set_index('raw_row_id')
                expected=previous.loc[ids,'predicted_logS'].to_numpy()
                max_difference=float(np.max(np.abs(expected-fixture_prediction)))
                if not np.allclose(expected,fixture_prediction,rtol=0,atol=1e-5):raise ValueError('Frozen-model inference does not reproduce saved predictions')
                reproduction.append({'arm':arm,'seed':seed,'fixture_rows':64,'max_absolute_prediction_difference':max_difference,'scaler_sha256':scaler_hash})
                status.update(stage='predicting_external');write_json(output/'experiment_status.json',status)
                scores,truth,prediction,variance,ids=evaluate(model,loader(frame),torch.device('cpu'))
                predicted=pd.DataFrame({'raw_row_id':ids,'measured_logS':truth,'predicted_logS':prediction,'predictive_variance':variance})
                predicted.to_csv(output/f'{arm}_seed_{seed}_predictions.csv',index=False)
                predictions[arm].append(predicted);members[arm].append({'seed':seed,'external':scores})
                status['completed_members'].append(f'{arm}_{seed}');write_json(output/'experiment_status.json',status)
                print(json.dumps({'arm':arm,'seed':seed,'external':scores}),flush=True)
        write_json(output/'frozen_inference_reproduction.json',reproduction)
        ensembles={}
        for arm in ('baseline','solvation'):
            combined=combine_predictions(predictions[arm],frame[['raw_row_id','logS']],seeds=(42,43,44))
            joined=frame.merge(combined[['raw_row_id','predicted_logS','predictive_variance']],on='raw_row_id',validate='one_to_one')
            joined.to_csv(output/f'{arm}_ensemble_predictions.csv',index=False)
            ensembles[arm]=joined
        result={'subset_rows':len(frame),'parent_solutes':int(frame.parent.nunique()),'members':members,
                'scopes':{},'test_scope_note':'New parent solutes absent from frozen model training/validation and both auxiliary sets. Leeds newly retrieved; SolProp previously audited. Not a prospective experimental campaign.'}
        scopes={'All eligible external data':np.ones(len(frame),dtype=bool),'Leeds only':frame.source.str.startswith('Leeds_').to_numpy()}
        for source in frame.source.unique():scopes[source]=frame.source.eq(source).to_numpy()
        for label,mask in scopes.items():
            selected=frame.loc[mask].reset_index(drop=True)
            b=ensembles['baseline'].loc[mask,'predicted_logS'].to_numpy();s=ensembles['solvation'].loc[mask,'predicted_logS'].to_numpy()
            result['scopes'][label]={'rows':len(selected),'parent_solutes':int(selected.parent.nunique()),
                'baseline':grouped_scores(selected,b),'solvation':grouped_scores(selected,s),
                'rmse_delta_solvation_minus_baseline':float(np.sqrt(np.mean((selected.logS-s)**2))-np.sqrt(np.mean((selected.logS-b)**2)))}
            if selected.parent.nunique()>=10:result['scopes'][label]['paired_rmse_uncertainty']=paired_bootstrap(selected,b,s)
        write_json(output/'metrics.json',result)
        write_report(root,inputs,output,result)
        status.update(stage='complete');write_json(output/'experiment_status.json',status)
        print(json.dumps(result,indent=2),flush=True)
    except Exception as exc:
        status.update(stage='failed',error=str(exc));write_json(output/'experiment_status.json',status);raise


def write_report(root,inputs,output,result):
    summary=json.loads((inputs/'audit_summary.json').read_text())
    overall=result['scopes']['All eligible external data'];leeds=result['scopes']['Leeds only']
    lines=['# External solubility validation','',
           f"Frozen three-seed ensembles were evaluated on {result['subset_rows']} measurements from {result['parent_solutes']} previously unseen parent solutes. All solutes were screened against every BigSolDB split, aqueous auxiliary training and validation, and solvation auxiliary training and validation in both molecular roles. The same filtering applies to both models. No training, checkpoint changes, ensemble weighting or tuning used these outcomes.",'',
           f"Leeds supplies {leeds['rows']} measurements on {leeds['parent_solutes']} solutes across acetone, benzene and ethanol. The additional SolProp measurements cover only two solutes and are secondary checks. Leeds Celsius temperatures were converted using the FASTSOLV authors' loader. Rows with unknown temperature, unsupported chemistry, overlap or ambiguous duplicate conditions were excluded before prediction.",'',
           '| Scope | Rows | Parent solutes | Baseline RMSE | Solvation RMSE | Baseline MAE | Solvation MAE |','|---|---:|---:|---:|---:|---:|---:|']
    conclusion=(f"On Leeds, solvation pretraining changed RMSE from {leeds['baseline']['rmse']:.4f} to {leeds['solvation']['rmse']:.4f} "
                f"and MAE from {leeds['baseline']['mae']:.4f} to {leeds['solvation']['mae']:.4f}. "
                'The external collection supports an improvement for this frozen comparison, but does not establish universal improvement across solvents or training splits.')
    lines[2:2]=[conclusion,'']
    for label,r in result['scopes'].items():
        lines.append(f"| {label} | {r['rows']} | {r['parent_solutes']} | {r['baseline']['rmse']:.4f} | {r['solvation']['rmse']:.4f} | {r['baseline']['mae']:.4f} | {r['solvation']['mae']:.4f} |")
    lines+=['','## Solute weighting and paired uncertainty','',
            '| Scope | Baseline solute balanced RMSE | Solvation solute balanced RMSE | RMSE change | Parent bootstrap 95% interval |','|---|---:|---:|---:|---|']
    for label in ('All eligible external data','Leeds only'):
        r=result['scopes'][label];ci=r['paired_rmse_uncertainty']['percentile_95_interval']
        lines.append(f"| {label} | {r['baseline']['solute_balanced_rmse']:.4f} | {r['solvation']['solute_balanced_rmse']:.4f} | {r['rmse_delta_solvation_minus_baseline']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines+=['','Negative paired RMSE change favors solvation pretraining. Parent-cluster bootstrap intervals use 2,000 resamples and condition on these fixed models and this collection; they do not include training or source-study uncertainty. Solute-balanced RMSE averages each parent solute’s mean squared error equally before taking the square root.','',
            '## Compatibility and limitations','',
            'The original descriptor cache is retained. New descriptors use FASTPROP 1.2.2 and the original RDKit 2026.9.1 in an isolated runtime; 20 reference molecules must reproduce the original finite-value pattern and descriptor values. Training-only descriptor statistics are reconstructed and checked against each frozen scaler. Each model also reproduces 64 previously saved benchmark predictions before external inference. External rows never enter scaler fitting or model optimization.','',
            'Parent matching is conservative, not a complete proof of chemical equivalence. Removing stereochemistry, salts and tautomer alternatives is for overlap detection only; labels remain attached to their exact measured structures. Solubility measurements can differ in pH, solid form and experimental protocol. Reaxys-derived Leeds labels lack detailed row-level source metadata for all these conditions. This is an external collection check, not proof of universal generalization or new experimental validation.','',
            'GDB-17 pretraining is not an ancestor of either frozen ensemble. It is therefore not an exclusion set for this comparison. Previously inspected SolProp labels are not a pristine blind test; Leeds was newly obtained for this evaluation. No comparison with published FASTSOLV numbers is directly matched to this stricter subset.','',
            '## Data audit','','| Source | Raw rows | Unseen compatible rows | Eligible rows before deduplication |','|---|---:|---:|---:|']
    for label,r in summary['sources'].items():lines.append(f"| {label} | {r['rows']} | {r['screened_unseen_rows']} | {r['primary_rows_before_deduplication']} |")
    lines+=['','## Sources','',
            '- [Leeds author data release](https://github.com/BNNLab/Solubility_data/tree/26f076ab68958707493db26a1b866342cbe89be2)',
            '- [FASTSOLV author data loader](https://github.com/JacksonBurns/fastsolv/blob/821cdda8ba5398ecb7a75104baac33195de1b413/paper/data/boobier.py)',
            '- [SolProp primary data](https://zenodo.org/records/5970538)','',
            f'[Frozen filtering protocol]({inputs/"protocol.json"}) · [Numerical results]({output/"metrics.json"})','']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for axis,arm in zip(axes[:2],('baseline','solvation')):
        predictions=pd.read_csv(output/f'{arm}_ensemble_predictions.csv')
        predictions=predictions.loc[predictions.source.str.startswith('Leeds_')]
        axis.scatter(predictions.logS,predictions.predicted_logS,s=12,alpha=.45)
        limits=[min(predictions.logS.min(),predictions.predicted_logS.min())-.2,max(predictions.logS.max(),predictions.predicted_logS.max())+.2]
        axis.plot(limits,limits,'k-',lw=1);axis.set(xlim=limits,ylim=limits,xlabel='Measured logS',ylabel='Predicted logS',
            title=f"{arm.capitalize()} — Leeds RMSE {leeds[arm]['rmse']:.3f}")
    solvents=['acetone','benzene','ethanol'];x=np.arange(3)
    for offset,arm in [(-.18,'baseline'),(.18,'solvation')]:
        axes[2].bar(x+offset,[result['scopes']['Leeds_'+s][arm]['rmse'] for s in solvents],width=.36,label=arm)
    axes[2].set(xticks=x,xticklabels=solvents,ylabel='External RMSE (logS)',title='Leeds by solvent');axes[2].legend(frameon=False)
    for axis in axes:axis.grid(alpha=.2)
    fig.tight_layout();figure=root/'outputs/ensol_external_validation.png';fig.savefig(figure,dpi=180);plt.close(fig)
    lines += [f'![External evaluation]({figure})','']
    (root/'report/external_solubility_validation.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
