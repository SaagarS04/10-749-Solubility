"""Recover fixed historical RMSE-selected weights, verify, then test matched ensembles."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from ensol.reassess_rmse import select_rmse
from ensol.run_aqueous_replication import baseline_dir, transfer_dir
from ensol.run_solvation_replication import solvation_dir
from ensol.run_hybrid_ensemble import write_json, combine_predictions


SEEDS=(42,43,44)
ARMS=('solvation','baseline','aqueous')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_directory(root, arm, seed):
    if arm=='baseline':return baseline_dir(root,seed)
    if arm=='aqueous':return transfer_dir(root,seed)/'finetuning'
    return solvation_dir(root,seed)/'finetuning'


def make_plan(root):
    members=[]
    for arm in ARMS:
        for seed in SEEDS:
            source=source_directory(root,arm,seed)
            history=source/f'ensol_seed_{seed}_history.json'
            rows=json.loads(history.read_text())
            if len(rows)!=30 or [r['epoch'] for r in rows]!=list(range(1,31)):
                raise ValueError(f'Expected complete 30-epoch original history: {history}')
            target=select_rmse(rows)
            retained=None
            for kind in ('best','latest'):
                p=source/f'ensol_seed_{seed}_{kind}.pt'
                if p.exists():
                    c=torch.load(p,map_location='cpu',weights_only=False)
                    if int(c['epoch'])==target['epoch']:retained=str(p.relative_to(root))
                    del c
                    if retained:break
            initialization=None
            if arm=='solvation':initialization=solvation_dir(root,seed)/'pretraining/paired_encoder.pt'
            if arm=='aqueous':initialization=transfer_dir(root,seed)/'pretraining/solute_encoder.pt'
            members.append({'arm':arm,'seed':seed,'source':str(source.relative_to(root)),
                            'history_sha256':sha(history),'target_epoch':target['epoch'],
                            'target_validation':target['validation'],
                            'retained_checkpoint':retained,
                            'retained_sha256':sha(root/retained) if retained else None,
                            'initialization':str(initialization.relative_to(root)) if initialization else None,
                            'initialization_sha256':sha(initialization) if initialization else None})
    inputs={p:sha(root/p) for p in ('data/processed/dataset.csv.gz','data/processed/mordred_2d.csv')}
    original=json.loads((root/'artifacts/ensol_solvation_transfer/protocol.json').read_text())
    if any(original['input_sha256'][p]!=h for p,h in inputs.items()):raise ValueError('Original dataset or descriptors changed')
    return {'seeds':list(SEEDS),'arms':list(ARMS),'members':members,'input_sha256':inputs,
            'selection':'Lowest validation RMSE within original 30 epochs, earliest exact tie',
            'recovery':'Reuse matching retained checkpoint, otherwise replay only through fixed selected epoch',
            'verification':'All recorded validation RMSE, MAE and Spearman values in replayed prefix within absolute 1e-6; selected epoch unchanged',
            'test_rule':'Evaluate all nine fixed members only after all validation recovery audits pass; equal three-seed ensembles',
            'test_history':'Reused benchmark previously inspected; not an untouched final holdout',
            'optimizer':'Adam','learning_rate':1e-4,'batch_size':32,'cpu_threads':6,'original_epoch_budget':30}


def prepare_retained(root, directory, member):
    if not member['retained_checkpoint']:return
    latest=directory/f"ensol_seed_{member['seed']}_latest.pt"
    history_path=directory/f"ensol_seed_{member['seed']}_history.json"
    if latest.exists():
        if not history_path.exists():
            existing=torch.load(latest,map_location='cpu',weights_only=False)
            write_json(history_path,existing['history'])
        return
    source=root/member['retained_checkpoint']
    payload=torch.load(source,map_location='cpu',weights_only=False)
    if payload['epoch']!=member['target_epoch']:raise ValueError('Retained checkpoint epoch mismatch')
    payload['config']={**payload['config'],'selection_metric':'rmse','epochs':member['target_epoch']}
    payload['best_selection_score']=-member['target_validation']['rmse']
    payload['rmse_recovery_source']={'path':member['retained_checkpoint'],'sha256':member['retained_sha256']}
    for kind in ('best','latest'):
        path=directory/f"ensol_seed_{member['seed']}_{kind}.pt"
        temporary=path.with_suffix('.tmp.pt');torch.save(payload,temporary);os.replace(temporary,path)
    write_json(history_path,payload['history'])
    del payload


def verify_prefix(original_rows, recovered_rows, atol=1e-6):
    by_epoch={r['epoch']:r for r in original_rows}
    if not recovered_rows or [r['epoch'] for r in recovered_rows]!=list(range(1,len(recovered_rows)+1)):
        raise ValueError('Recovered history is not the complete expected prefix')
    maximum=0.
    for row in recovered_rows:
        expected=by_epoch[row['epoch']]['validation']
        for key in ('rmse','mae','spearman_r'):
            difference=abs(row['validation'][key]-expected[key])
            if not np.isfinite(difference) or difference>atol:
                raise ValueError(f"Recovery diverged at epoch {row['epoch']}, {key}: {difference}")
            maximum=max(maximum,difference)
    return maximum


def validation_recovery_audit(original_rows, recovered_rows, selected_epoch, target_epoch, atol=1e-6):
    maximum=verify_prefix(original_rows,recovered_rows,atol)
    if len(recovered_rows)!=target_epoch:raise ValueError('Recovered prefix length differs from target epoch')
    if selected_epoch!=target_epoch or select_rmse(recovered_rows)['epoch']!=target_epoch:
        raise ValueError('Recovered checkpoint selection differs from historical selection')
    return {'passed':True,'verified_epochs':len(recovered_rows),'max_absolute_metric_difference':maximum,'absolute_tolerance':atol}


def command_for(root,directory,member,test=False):
    command=[sys.executable,'-u','-m','ensol.train','--descriptor-hybrid','--selection-metric','rmse',
             '--epochs',str(member['target_epoch']),'--seed',str(member['seed']),'--cpu-threads','6',
             '--device','cpu','--learning-rate','0.0001','--optimizer','adam','--weight-decay','0',
             '--log-training-evaluation','--output-dir',str(directory)]
    if not test:command.append('--validation-only')
    if member['arm']=='solvation':command+=['--solvation-pretrained-pair',str(root/member['initialization'])]
    if member['arm']=='aqueous':command+=['--aqueous-pretrained-solute',str(root/member['initialization'])]
    return command


def plot_progress(root,output,plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(13,10),sharex=True,sharey=True)
    for member in plan['members']:
        arm,seed=member['arm'],member['seed'];axis=axes[ARMS.index(arm),SEEDS.index(seed)]
        original=json.loads((root/member['source']/f'ensol_seed_{seed}_history.json').read_text())
        axis.plot([r['epoch'] for r in original],[r['validation']['rmse'] for r in original],color='gray',alpha=.6,label='Original 30-epoch history')
        path=output/arm/f'seed_{seed}'/f'ensol_seed_{seed}_history.json'
        if path.exists():
            try:rows=json.loads(path.read_text())
            except json.JSONDecodeError:rows=[]
            axis.plot([r['epoch'] for r in rows],[r['validation']['rmse'] for r in rows],'b.-',markersize=3,label='Recovered prefix')
        axis.scatter([member['target_epoch']],[member['target_validation']['rmse']],marker='*',s=90,color='tab:red',zorder=4,label='Fixed RMSE selection')
        axis.set(title=f'{arm}, seed {seed}',xlim=(1,30));axis.grid(alpha=.2)
    for axis in axes[-1]:axis.set_xlabel('Fine-tuning epoch')
    for axis in axes[:,0]:axis.set_ylabel('Validation RMSE (logS)')
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Recovery of fixed validation RMSE checkpoints');fig.tight_layout(rect=(0,0,1,.97))
    path=root/'outputs/ensol_rmse_recovery_learning_curves.png';temporary=path.with_suffix('.tmp.png')
    fig.savefig(temporary,dpi=150);os.replace(temporary,path);plt.close(fig)


def run_stage(root,output,plan,member,status,test=False):
    directory=output/member['arm']/f"seed_{member['seed']}";directory.mkdir(parents=True,exist_ok=True)
    if not test:prepare_retained(root,directory,member)
    command=command_for(root,directory,member,test)
    name='test_evaluation' if test else 'recovery'
    write_json(directory/f'{name}_command.json',command)
    original=json.loads((root/member['source']/f"ensol_seed_{member['seed']}_history.json").read_text())
    with (directory/f'{name}.log').open('a') as log:
        child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        status.update(stage=name,arm=member['arm'],seed=member['seed'],pid=child.pid,
                      target_epoch=member['target_epoch'],completed_epoch=0)
        status.pop('validation',None)
        write_json(output/'experiment_status.json',status)
        previous=None
        while child.poll() is None:
            path=directory/f"ensol_seed_{member['seed']}_history.json"
            if path.exists() and path.stat().st_mtime_ns!=previous:
                try:rows=json.loads(path.read_text())
                except json.JSONDecodeError:time.sleep(2);continue
                previous=path.stat().st_mtime_ns
                if not test:
                    try:verify_prefix(original,rows)
                    except Exception:
                        child.terminate();child.wait(timeout=30)
                        raise
                status.update(completed_epoch=rows[-1]['epoch'],validation=rows[-1]['validation'])
                write_json(output/'experiment_status.json',status);plot_progress(root,output,plan)
                print(json.dumps(status),flush=True)
            time.sleep(10)
    if child.returncode:raise RuntimeError(f"{name} failed for {member['arm']} seed {member['seed']}: {child.returncode}")
    if not test:
        rows=json.loads((directory/f"ensol_seed_{member['seed']}_history.json").read_text())
        metrics=json.loads((directory/f"ensol_seed_{member['seed']}_metrics.json").read_text())
        audit=validation_recovery_audit(original,rows,metrics['best_epoch'],member['target_epoch'])
        for key in ('rmse','mae','spearman_r'):
            if abs(metrics['validation'][key]-member['target_validation'][key])>1e-6:
                raise ValueError('Reloaded selected checkpoint does not reproduce expected metrics')
        audit.update(arm=member['arm'],seed=member['seed'],reused_checkpoint=member['retained_checkpoint'],
                     historical_search_epochs=30,recovery_epochs=member['target_epoch'])
        write_json(directory/'recovery_audit.json',audit)


def summarize(root,output,plan):
    from ensol.train import metrics
    frame=pd.read_csv(root/'data/processed/dataset.csv.gz')
    expected=frame.loc[frame.split.eq('test'),['raw_row_id','logS']]
    results={}
    for arm in ARMS:
        members=[];predictions=[]
        for seed in SEEDS:
            directory=output/arm/f'seed_{seed}'
            result=json.loads((directory/f'ensol_seed_{seed}_metrics.json').read_text())
            if result['config']['selection_metric']!='rmse':raise ValueError('Incorrect test checkpoint selection')
            members.append({'seed':seed,'selected_epoch':result['best_epoch'],'validation':result['validation'],'test':result['test']})
            predictions.append(pd.read_csv(directory/f'ensol_seed_{seed}_test_predictions.csv'))
        combined=combine_predictions(predictions,expected,seeds=SEEDS)
        combined.to_csv(output/f'{arm}_ensemble_predictions.csv',index=False)
        results[arm]={'members':members,'ensemble':metrics(combined.measured_logS.to_numpy(),combined.predicted_logS.to_numpy())}
    summary={'seeds':list(SEEDS),'selection':plan['selection'],'aggregation':'Equal mean of all three fixed seed predictions',
             'arms':results,'benchmark_note':plan['test_history'],'test_evaluated':True,
             'uncertainty_note':'Moment variance is saved but calibration is not established; ensemble NLL is not computed'}
    write_json(output/'ensemble_comparison.json',summary)
    lines=['# RMSE selected ensemble comparison','',
           'Three fixed seeds compare no pretraining, aqueous pretraining and solvation pretraining with the same descriptor hybrid. Each checkpoint minimizes validation RMSE over its original 30-epoch history. Missing weights were recovered by replaying the training prefix through that fixed epoch; matching retained checkpoints were reused. Every recovered prefix passed validation reproduction checks before any new test evaluation. No weights or members were selected from test results.','',
           'The benchmark test set has been inspected in earlier experiments. These are exploratory results on a reused benchmark, not a pristine final holdout. Auxiliary data and pretraining budgets differ.','',
           '| Method | Ensemble test RMSE | MAE | Spearman |','|---|---:|---:|---:|']
    for arm in ARMS:
        v=results[arm]['ensemble'];lines.append(f"| {arm} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['spearman_r']:.4f} |")
    lines+=['','## Members','','| Method | Seed | Selected epoch | Validation RMSE | Test RMSE | Test MAE |','|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for r in results[arm]['members']:lines.append(f"| {arm} | {r['seed']} | {r['selected_epoch']} | {r['validation']['rmse']:.4f} | {r['test']['rmse']:.4f} | {r['test']['mae']:.4f} |")
    lines+=['',f"![Recovery curves]({root/'outputs/ensol_rmse_recovery_learning_curves.png'})",'',f"[Numerical results]({output/'ensemble_comparison.json'})",'']
    (root/'report/rmse_selected_ensemble_comparison.md').write_text('\n'.join(lines))
    return summary


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    output=root/'artifacts/ensol_rmse_recovery';output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=make_plan(root);p=output/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=plan:raise ValueError('Recovery inputs or fixed protocol changed')
    write_json(p,plan)
    status={'stage':'starting','runner_pid':os.getpid(),'recovered_members':[],'test_evaluated':False}
    write_json(output/'experiment_status.json',status);plot_progress(root,output,plan)
    try:
        for member in plan['members']:
            directory=output/member['arm']/f"seed_{member['seed']}"
            audit=directory/'recovery_audit.json'
            if not audit.exists():run_stage(root,output,plan,member,status)
            if not json.loads(audit.read_text())['passed']:raise ValueError('Prior recovery audit did not pass')
            status['recovered_members'].append(f"{member['arm']}_{member['seed']}")
            write_json(output/'experiment_status.json',status)
        write_json(output/'all_validation_recoveries_passed.json',{'passed':True,'members':status['recovered_members'],
                   'protocol_sha256':sha(p),'new_test_evaluation_started':False})
        for member in plan['members']:
            directory=output/member['arm']/f"seed_{member['seed']}"
            result=directory/f"ensol_seed_{member['seed']}_metrics.json"
            if not result.exists() or 'test' not in json.loads(result.read_text()):run_stage(root,output,plan,member,status,test=True)
        summarize(root,output,plan);plot_progress(root,output,plan)
        status.update(stage='complete',test_evaluated=True);status.pop('pid',None)
        write_json(output/'experiment_status.json',status)
    except Exception as exc:
        status.update(stage='failed',error=str(exc));write_json(output/'experiment_status.json',status)
        raise


if __name__=='__main__':main()
