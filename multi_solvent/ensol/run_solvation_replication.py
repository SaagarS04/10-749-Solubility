"""Paired three-seed replication of solvation pretraining versus both controls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ensol.run_hybrid_ensemble import write_json,combine_predictions
from ensol.run_aqueous_replication import baseline_dir,transfer_dir as aqueous_dir


SEEDS=(42,43,44)


def solvation_dir(root,seed):
    return root/'artifacts/ensol_solvation_transfer' if seed==42 else root/'artifacts/ensol_solvation_replication'/f'seed_{seed}'


def validation_gate(pairs):
    return (len(pairs)==3 and
            all(p['solvation_validation']['rmse']<p['aqueous_validation']['rmse'] for p in pairs) and
            float(np.mean([p['solvation_validation']['mae']-p['aqueous_validation']['mae'] for p in pairs]))<0)


def summarize_validation(root):
    pairs=[]
    for seed in SEEDS:
        rows={}
        directories={'baseline':baseline_dir(root,seed),'aqueous':aqueous_dir(root,seed)/'finetuning',
                     'solvation':solvation_dir(root,seed)/'finetuning'}
        for kind,directory in directories.items():
            result=json.loads((directory/f'ensol_seed_{seed}_metrics.json').read_text())
            for key,expected in (('seed',seed),('epochs',30),('parameter_count',4058121),('learning_rate',1e-4),('batch_size',32)):
                if result['config'][key]!=expected:raise ValueError(f'Mismatched {kind} {key}, seed {seed}')
            rows[kind]=result
        audit=json.loads((directories['solvation']/'initialization_audit.json').read_text())
        if not audit['remaining_weights_unchanged'] or not audit['rng_unchanged_by_transfer']:
            raise ValueError(f'Initialization mismatch for seed {seed}')
        aux=json.loads((solvation_dir(root,seed)/'pretraining/metrics.json').read_text())
        original=json.loads((solvation_dir(root,42)/'pretraining/metrics.json').read_text())
        if aux['dataset_sha256']!=original['dataset_sha256']:raise ValueError('Auxiliary dataset differs between seeds')
        pairs.append({'seed':seed,**{kind+'_best_epoch':r['best_epoch'] for kind,r in rows.items()},
                      **{kind+'_validation':r['validation'] for kind,r in rows.items()},
                      'delta_solvation_minus_aqueous':{k:rows['solvation']['validation'][k]-rows['aqueous']['validation'][k] for k in ('rmse','mae','spearman_r','nll')},
                      'delta_solvation_minus_baseline':{k:rows['solvation']['validation'][k]-rows['baseline']['validation'][k] for k in ('rmse','mae','spearman_r','nll')}})
    stats={}
    for metric in ('rmse','mae','spearman_r','nll'):
        values={kind:np.array([p[kind+'_validation'][metric] for p in pairs]) for kind in ('baseline','aqueous','solvation')}
        stats[metric]={kind:{'mean':float(v.mean()),'sample_std':float(v.std(ddof=1))} for kind,v in values.items()}
        for control in ('baseline','aqueous'):
            delta=values['solvation']-values[control]
            stats[metric]['paired_delta_vs_'+control]={'mean':float(delta.mean()),'sample_std':float(delta.std(ddof=1))}
    return {'seeds':list(SEEDS),'pairs':pairs,'statistics':stats,'validation_gate_passed':validation_gate(pairs),
            'test_gate':'Solvation RMSE lower than aqueous for each seed; mean solvation MAE lower than aqueous. Fixed before new seed results.',
            'limitations':'Three training seeds on one split, not independent split replication. Auxiliary tasks and pretraining compute differ; downstream settings are matched.'}


def plot_progress(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(11,10),sharex=True)
    for row,seed in enumerate(SEEDS):
        for label,directory,color in [('No pretraining',baseline_dir(root,seed),'tab:orange'),
                                      ('Aqueous pretraining',aqueous_dir(root,seed)/'finetuning','tab:green'),
                                      ('Solvation pretraining',solvation_dir(root,seed)/'finetuning','tab:blue')]:
            path=directory/f'ensol_seed_{seed}_history.json'
            if not path.exists():continue
            try:history=json.loads(path.read_text())
            except json.JSONDecodeError:continue
            for axis,metric in zip(axes[row],('rmse','spearman_r')):
                axis.plot([r['epoch'] for r in history],[r['validation'][metric] for r in history],'.-',label=label,color=color,markersize=3)
        for axis,title in zip(axes[row],('Validation RMSE','Validation Spearman')):
            axis.set(title=f'Seed {seed}',ylabel=title,xlim=(1,30));axis.grid(alpha=.2);axis.legend(frameon=False,fontsize=8)
    for axis in axes[-1]:axis.set_xlabel('Fine-tuning epoch')
    fig.suptitle('Paired solvation-transfer replication');fig.tight_layout(rect=(0,0,1,.97))
    path=root/'outputs/ensol_solvation_replication_learning_curves.png';temporary=path.with_suffix('.tmp.png')
    fig.savefig(temporary,dpi=160);os.replace(temporary,path);plt.close(fig)


def ensemble_comparison(root,output):
    from ensol.train import metrics
    frame=pd.read_csv(root/'data/processed/dataset.csv.gz')
    expected=frame.loc[frame.split.eq('test'),['raw_row_id','logS']]
    result={'seeds':list(SEEDS),'aggregation':'Equal-weight mean, identical seeds for all three ensembles','members':{}}
    for kind in ('baseline','aqueous','solvation'):
        predictions=[];members=[]
        for seed in SEEDS:
            directory=baseline_dir(root,seed) if kind=='baseline' else (aqueous_dir(root,seed)/'finetuning' if kind=='aqueous' else solvation_dir(root,seed)/'finetuning')
            predictions.append(pd.read_csv(directory/f'ensol_seed_{seed}_test_predictions.csv'))
            members.append({'seed':seed,'test':json.loads((directory/f'ensol_seed_{seed}_metrics.json').read_text())['test']})
        combined=combine_predictions(predictions,expected,seeds=SEEDS)
        combined.to_csv(output/f'{kind}_ensemble_test_predictions.csv',index=False)
        result[kind]=metrics(combined.measured_logS.to_numpy(),combined.predicted_logS.to_numpy())
        result['members'][kind]=members
    write_json(output/'test_ensemble_comparison.json',result)
    return result


def write_report(root,output,summary,test):
    lines=['# Solvation transfer replication results','',
           'Three paired seeds compare no pretraining, aqueous pretraining and CombiSolv-QM pretraining. The data splits, downstream architecture, Adam settings, batch size and 30-epoch fine-tuning budget are fixed. Checkpoints are selected by validation Spearman. The auxiliary datasets, tasks and compute budgets differ.','',
           '| Seed | No pretraining RMSE | Aqueous RMSE | Solvation RMSE | Change versus aqueous |',
           '|---|---:|---:|---:|---:|']
    for pair in summary['pairs']:
        lines.append(f"| {pair['seed']} | {pair['baseline_validation']['rmse']:.4f} | {pair['aqueous_validation']['rmse']:.4f} | {pair['solvation_validation']['rmse']:.4f} | {pair['delta_solvation_minus_aqueous']['rmse']:+.4f} |")
    stat=summary['statistics']['rmse']['paired_delta_vs_aqueous']
    lines+=['',f"Mean paired validation RMSE change versus aqueous pretraining: {stat['mean']:+.4f}, with sample standard deviation {stat['sample_std']:.4f}.",'',
            'The predeclared test-evaluation rule requires lower solvation-pretrained validation RMSE in all three seeds and lower mean MAE relative to aqueous pretraining. '
            +('The rule passed.' if summary['validation_gate_passed'] else 'The rule did not pass; no new test evaluation was performed.'),'',
            'This is a three-seed comparison on one fixed split, not a significance test or proof of improvement across datasets.']
    if test is not None:
        lines+=['','## Matched test ensembles','','Each ensemble averages the same three seeds with equal weights. No members or weights are selected by test performance.','',
                '| Method | Test RMSE | Test MAE | Test Spearman |','|---|---:|---:|---:|']
        for kind,label in [('baseline','No pretraining'),('aqueous','Aqueous pretraining'),('solvation','Solvation pretraining')]:
            t=test[kind];lines.append(f"| {label} | {t['rmse']:.4f} | {t['mae']:.4f} | {t['spearman_r']:.4f} |")
    lines+=['',f"![Paired learning curves]({root/'outputs/ensol_solvation_replication_learning_curves.png'})",'',
            f"[Validation details]({output/'validation_comparison.json'})",'']
    (root/'report/solvation_transfer_replication.md').write_text('\n'.join(lines))


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    output=root/'artifacts/ensol_solvation_replication';output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol={'seeds':list(SEEDS),'new_seeds':[43,44],'reuse_seed_42':True,'pretraining_max_epochs':5,'pretraining_patience':2,
              'finetuning_epochs':30,'lr':1e-4,'batch_size':32,'splits_fixed':True,
              'test_gate':'All three paired solvation validation RMSEs lower than aqueous, and lower mean MAE than aqueous',
              'test_ensembles':'Same three seeds and equal weights in baseline, aqueous and solvation arms',
              'input_sha256':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in (
                  'data/pretraining/solvation_pilot/dataset.csv.gz','data/processed/dataset.csv.gz','data/processed/mordred_2d.csv')}}
    original=json.loads((solvation_dir(root,42)/'protocol.json').read_text())
    if original['input_sha256']!=protocol['input_sha256']:raise ValueError('Inputs differ from seed-42 pilot')
    p=output/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Replication protocol changed')
    write_json(p,protocol)
    status_path=output/'experiment_status.json'
    status={'stage':'starting','runner_pid':os.getpid(),'completed_seeds':[42],'test_evaluated':False}
    write_json(status_path,status);plot_progress(root)
    for seed in SEEDS[1:]:
        directory=solvation_dir(root,seed);directory.mkdir(exist_ok=True)
        if (directory/'comparison.json').exists():status['completed_seeds'].append(seed);continue
        command=[sys.executable,'-u','-m','ensol.run_solvation_transfer','--seed',str(seed),'--output-dir',str(directory)]
        print(f'Starting complete solvation transfer replication for seed {seed}',flush=True)
        with (directory/'experiment.log').open('a') as log:
            child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            status.update(stage='replicating',seed=seed,worker_pid=child.pid);write_json(status_path,status)
            previous=None
            while child.poll() is None:
                path=directory/'experiment_status.json'
                if path.exists():
                    try:progress=json.loads(path.read_text())
                    except json.JSONDecodeError:time.sleep(2);continue
                    if progress!=previous:
                        previous=progress
                        status.update(stage=progress['stage'],seed=seed,pid=progress.get('pid'),completed_epoch=progress.get('completed_epoch',0))
                        if 'pretraining_progress' in progress:status['pretraining_progress']=progress['pretraining_progress']
                        else:status.pop('pretraining_progress',None)
                        write_json(status_path,status);plot_progress(root)
                        print(json.dumps({'seed':seed,'progress':progress}),flush=True)
                time.sleep(15)
        if child.returncode:
            status.update(stage='failed',returncode=child.returncode);write_json(status_path,status);raise SystemExit(child.returncode)
        status['completed_seeds'].append(seed);write_json(status_path,status)
    summary=summarize_validation(root)
    write_json(output/'validation_comparison.json',summary)
    test=None
    if summary['validation_gate_passed']:
        for seed in SEEDS:
            directory=solvation_dir(root,seed)
            command=[sys.executable,'-u','-m','ensol.train','--descriptor-hybrid','--solvation-pretrained-pair',str(directory/'pretraining/paired_encoder.pt'),
                     '--epochs','30','--seed',str(seed),'--cpu-threads','6','--device','cpu','--log-training-evaluation','--output-dir',str(directory/'finetuning')]
            with (directory/'test_evaluation.log').open('a') as log:
                child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
                status.update(stage='test_evaluation',seed=seed,pid=child.pid);write_json(status_path,status)
                code=child.wait()
            if code:
                status.update(stage='failed',failed_stage='test_evaluation',returncode=code);write_json(status_path,status);raise SystemExit(code)
            member_status_path=directory/'experiment_status.json';member_status=json.loads(member_status_path.read_text())
            member_status['test_evaluated']=True;write_json(member_status_path,member_status)
        test=ensemble_comparison(root,output)
    plot_progress(root);write_report(root,output,summary,test)
    status.update(stage='complete',completed_seeds=list(SEEDS),test_evaluated=test is not None,validation_gate_passed=summary['validation_gate_passed'])
    status.pop('pid',None);status.pop('worker_pid',None);status.pop('pretraining_progress',None)
    write_json(status_path,status);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
