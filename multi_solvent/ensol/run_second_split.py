"""Fixed three-seed second-split comparison, with fresh auxiliary exclusions."""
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


SEEDS=(42,43,44)
ARMS=('baseline','solvation')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_prepared_data(dataset,auxiliary):
    groups={part:set(dataset.loc[dataset.split.eq(part),'solute_parent']) for part in ('train','validation','test')}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        if not groups[a].isdisjoint(groups[b]):raise ValueError('Downstream parent leakage')
    protected=groups['validation']|groups['test']
    if not protected.isdisjoint(set(auxiliary.solute_parent)|set(auxiliary.solvent_parent)):
        raise ValueError('Held-out parent exposed in auxiliary molecular role')
    train=auxiliary.loc[auxiliary.auxiliary_split.eq('train')]
    valid=auxiliary.loc[auxiliary.auxiliary_split.eq('validation')]
    if not set(valid.solute_parent).isdisjoint(set(train.solute_parent)|set(train.solvent_parent)):
        raise ValueError('Auxiliary validation parent exposed in training')
    if not set(valid.solute_parent).isdisjoint(set(dataset.solute_parent)):
        raise ValueError('Auxiliary validation contains downstream solutes')
    return {'passed':True,'downstream_split_parent_counts':{k:len(v) for k,v in groups.items()},
            'auxiliary_protected_parent_overlap':0,'auxiliary_validation_training_overlap':0}


def fine_command(root,directory,seed,pretrained=None,test=False):
    command=[sys.executable,'-u','-m','ensol.train','--dataset',str(root/'data/second_split/dataset.csv.gz'),
             '--descriptor-hybrid','--selection-metric','rmse','--epochs','30','--seed',str(seed),
             '--cpu-threads','6','--device','cpu','--learning-rate','0.0001','--optimizer','adam',
             '--weight-decay','0','--log-training-evaluation','--output-dir',str(directory)]
    if pretrained:command+=['--solvation-pretrained-pair',str(pretrained)]
    if not test:command.append('--validation-only')
    return command


def plot_progress(root,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(14,10))
    for row,seed in enumerate(SEEDS):
        p=output/f'seed_{seed}/pretraining/history.json'
        if p.exists():
            try:h=json.loads(p.read_text())
            except json.JSONDecodeError:h=[]
            axes[row,0].plot([r['epoch'] for r in h],[r['validation']['rmse_kcal_mol'] for r in h],'.-')
        axes[row,0].set(title=f'Seed {seed}: auxiliary task',xlabel='Pretraining epoch',ylabel='Validation RMSE (kcal/mol)')
        for arm in ARMS:
            p=output/f'seed_{seed}'/arm/f'ensol_seed_{seed}_history.json'
            if not p.exists():continue
            try:h=json.loads(p.read_text())
            except json.JSONDecodeError:continue
            for axis,kind in zip(axes[row,1:],('train_evaluation','validation')):
                axis.plot([r['epoch'] for r in h],[r[kind]['rmse'] for r in h],'.-',label=arm,markersize=3)
        for axis,label in zip(axes[row,1:],('Training RMSE','Validation RMSE')):
            axis.set(title=f'Seed {seed}: {label}',xlabel='Fine-tuning epoch',ylabel='RMSE (logS)',xlim=(1,30))
            if axis.lines:axis.legend(frameon=False,fontsize=8)
        for axis in axes[row]:axis.grid(alpha=.2)
    fig.suptitle('Independent second split — fixed three-seed replication');fig.tight_layout(rect=(0,0,1,.97))
    p=root/'outputs/ensol_second_split_learning_curves.png';tmp=p.with_suffix('.tmp.png')
    fig.savefig(tmp,dpi=150);os.replace(tmp,p);plt.close(fig)


def execute(root,output,status,label,seed,directory,command,history_name,done_name):
    directory.mkdir(parents=True,exist_ok=True)
    done=directory/done_name
    if done.exists():return
    write_json(directory/'command.json',command)
    with (directory/'training.log').open('a') as log:
        child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        status.update(stage=label,seed=seed,pid=child.pid,completed_epoch=0)
        status.pop('validation',None);status.pop('pretraining_progress',None)
        write_json(output/'experiment_status.json',status)
        previous=None
        while child.poll() is None:
            p=directory/history_name
            changed=False
            if p.exists() and p.stat().st_mtime_ns!=previous:
                try:h=json.loads(p.read_text())
                except json.JSONDecodeError:time.sleep(2);continue
                previous=p.stat().st_mtime_ns
                status.update(completed_epoch=h[-1]['epoch'],validation=h[-1]['validation']);changed=True
                plot_progress(root,output)
            p=directory/'progress.json'
            if label=='pretraining' and p.exists():
                try:progress=json.loads(p.read_text())
                except json.JSONDecodeError:progress=None
                if progress is not None and progress!=status.get('pretraining_progress'):
                    status['pretraining_progress']=progress;changed=True
            if changed:print(json.dumps(status),flush=True)
            write_json(output/'experiment_status.json',status);time.sleep(15)
    if child.returncode:raise RuntimeError(f'{label}, seed {seed}, failed: {child.returncode}')
    if not done.exists():raise RuntimeError(f'Missing completed output: {done}')


def summarize_validation(root,output):
    from ensol.reassess_rmse import select_rmse
    records=[]
    for seed in SEEDS:
        row={'seed':seed}
        for arm in ARMS:
            directory=output/f'seed_{seed}'/arm
            m=json.loads((directory/f'ensol_seed_{seed}_metrics.json').read_text())
            h=json.loads((directory/f'ensol_seed_{seed}_history.json').read_text())
            if len(h)!=30 or m['best_epoch']!=select_rmse(h)['epoch']:raise ValueError('Incorrect selection or fine-tuning budget')
            for key,value in [('selection_metric','rmse'),('optimizer','adam'),('weight_decay',0),('learning_rate',1e-4),('seed',seed),('batch_size',32),('parameter_count',4058121)]:
                if m['config'][key]!=value:raise ValueError(f'Mismatched configuration: {key}')
            row[arm]={'epoch':m['best_epoch'],'validation':m['validation']}
        baseline=output/f'seed_{seed}/baseline/descriptor_scalers.npz'
        transferred=output/f'seed_{seed}/solvation/descriptor_scalers.npz'
        with np.load(baseline) as a,np.load(transferred) as b:
            if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):raise ValueError('Unmatched training scalers')
        audit=json.loads((output/f'seed_{seed}/solvation/initialization_audit.json').read_text())
        if not audit['remaining_weights_unchanged'] or not audit['rng_unchanged_by_transfer']:raise ValueError('Initialization audit failed')
        row['rmse_delta']=row['solvation']['validation']['rmse']-row['baseline']['validation']['rmse']
        records.append(row)
    summary={'paired_seeds':records,'test_evaluated':False,
             'note':'All fixed arms proceed to test regardless of validation ordering; only configuration and leakage checks gate evaluation.'}
    write_json(output/'validation_comparison.json',summary);return summary


def summarize_test(root,output):
    from ensol.train import metrics
    frame=pd.read_csv(root/'data/second_split/dataset.csv.gz')
    expected=frame.loc[frame.split.eq('test'),['raw_row_id','logS']]
    results={}
    for arm in ARMS:
        predictions=[];members=[]
        for seed in SEEDS:
            directory=output/f'seed_{seed}'/arm
            m=json.loads((directory/f'ensol_seed_{seed}_metrics.json').read_text())
            predictions.append(pd.read_csv(directory/f'ensol_seed_{seed}_test_predictions.csv'))
            members.append({'seed':seed,'epoch':m['best_epoch'],'validation':m['validation'],'test':m['test']})
        combined=combine_predictions(predictions,expected,seeds=SEEDS)
        combined.to_csv(output/f'{arm}_ensemble_predictions.csv',index=False)
        results[arm]={'members':members,'ensemble':metrics(combined.measured_logS.to_numpy(),combined.predicted_logS.to_numpy())}
    first=json.loads((root/'artifacts/ensol_rmse_recovery/ensemble_comparison.json').read_text())
    result={'split_seed':3512,'second_split':results,
            'first_split':{arm:first['arms'][arm] for arm in ARMS},
            'comparison_note':'Second split groups conservative parent identities; original split groups exact solutes. Datasets overlap, so splits are not independent experimental samples. Both use the same architecture, three seeds, 30 downstream epochs and RMSE selection. Auxiliary exclusions were rebuilt before any second-split training.'}
    write_json(output/'ensemble_comparison.json',result)
    lines=['# Second split solvation pretraining replication','',result['comparison_note'],'',
           '| Split | Ensemble | Test RMSE | Test MAE | Test Spearman |','|---|---|---:|---:|---:|']
    for split,collection in [('Original',result['first_split']),('Second',results)]:
        for arm in ARMS:
            v=collection[arm]['ensemble'];lines.append(f"| {split} | {arm} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['spearman_r']:.4f} |")
    lines+=['','## Paired second split members','','| Seed | Baseline validation RMSE | Solvation validation RMSE | Baseline test RMSE | Solvation test RMSE |','|---|---:|---:|---:|---:|']
    for b,s in zip(results['baseline']['members'],results['solvation']['members']):
        lines.append(f"| {b['seed']} | {b['validation']['rmse']:.4f} | {s['validation']['rmse']:.4f} | {b['test']['rmse']:.4f} | {s['test']['rmse']:.4f} |")
    lines+=['','New solvation pretraining runs use the original unfiltered CombiSolv-QM source, screened to remove new validation/test parent identities from both molecular roles. Auxiliary validation parents are absent from auxiliary training in either role and absent from all downstream solutes. Descriptor statistics use only the new downstream training partition. Random initialization outside transferred modules is paired by seed.','',
            'This is a fixed replication on another partition, not a new experimental collection. The second partition was frozen before training. Test evaluation includes every predefined member, regardless of which arm performed better on validation. Model uncertainty is not established by three seeds or two overlapping splits.','',
            f"![Second split learning curves]({root/'outputs/ensol_second_split_learning_curves.png'})",'',
            f"[Frozen protocol]({output/'protocol.json'}) · [Prepared data manifest]({root/'data/second_split/manifest.json'})",'']
    (root/'report/second_split_replication.md').write_text('\n'.join(lines))


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    output=root/'artifacts/ensol_second_split';output.mkdir(exist_ok=True)
    import fcntl
    lock=(output/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dataset=root/'data/second_split/dataset.csv.gz';auxiliary=root/'data/second_split/solvation_dataset.csv.gz'
    audit=validate_prepared_data(pd.read_csv(dataset),pd.read_csv(auxiliary))
    protocol={'split_seed':3512,'split_unit':'parent solute','seeds':list(SEEDS),'arms':list(ARMS),
              'pretraining_max_epochs':5,'pretraining_patience':2,'pretraining_selection':'auxiliary validation RMSE',
              'finetuning_epochs':30,'selection_metric':'rmse','optimizer':'Adam','learning_rate':1e-4,
              'batch_size':32,'cpu_threads':6,'test_policy':'Evaluate all predefined members after all six fine-tuning runs complete and audits pass, regardless of validation performance',
              'input_sha256':{str(p.relative_to(root)):sha(p) for p in (dataset,auxiliary,root/'data/processed/mordred_2d.csv')}}
    p=output/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Second-split protocol changed on resume')
    write_json(p,protocol);write_json(output/'leakage_audit.json',audit)
    status={'stage':'starting','runner_pid':os.getpid(),'completed_stages':[],'test_evaluated':False}
    write_json(output/'experiment_status.json',status);plot_progress(root,output)
    try:
        for seed in SEEDS:
            directory=output/f'seed_{seed}';pretrain=directory/'pretraining'
            command=[sys.executable,'-u','-m','pretraining.train_solvation','--seed',str(seed),'--dataset',str(auxiliary),
                     '--downstream-dataset',str(dataset),'--output-dir',str(pretrain)]
            execute(root,output,status,'pretraining',seed,pretrain,command,'history.json','metrics.json')
            status['completed_stages'].append(f'pretraining_{seed}')
            for arm in ('solvation','baseline'):
                d=directory/arm;source=pretrain/'paired_encoder.pt' if arm=='solvation' else None
                execute(root,output,status,arm,seed,d,fine_command(root,d,seed,source),
                        f'ensol_seed_{seed}_history.json',f'ensol_seed_{seed}_metrics.json')
                status['completed_stages'].append(f'{arm}_{seed}')
                write_json(output/'experiment_status.json',status)
        summarize_validation(root,output)
        write_json(output/'all_pretest_audits_passed.json',{'passed':True,'protocol_sha256':sha(p)})
        for seed in SEEDS:
            for arm in ARMS:
                directory=output/f'seed_{seed}'/arm
                m=json.loads((directory/f'ensol_seed_{seed}_metrics.json').read_text())
                if 'test' in m:continue
                source=output/f'seed_{seed}/pretraining/paired_encoder.pt' if arm=='solvation' else None
                execute(root,output,status,'test_'+arm,seed,directory,fine_command(root,directory,seed,source,test=True),
                        f'ensol_seed_{seed}_history.json',f'ensol_seed_{seed}_test_predictions.csv')
        summarize_test(root,output);plot_progress(root,output)
        status.update(stage='complete',test_evaluated=True);status.pop('pid',None);status.pop('pretraining_progress',None)
        write_json(output/'experiment_status.json',status)
    except Exception as exc:
        status.update(stage='failed',error=str(exc));write_json(output/'experiment_status.json',status);raise


if __name__=='__main__':main()
