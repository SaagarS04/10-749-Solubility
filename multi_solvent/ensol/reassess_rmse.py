"""Read-only retrospective validation selection audit; never evaluates test data."""
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import torch

from ensol.run_aqueous_replication import baseline_dir, transfer_dir
from ensol.run_solvation_replication import solvation_dir
from ensol.run_hybrid_ensemble import write_json


def select_rmse(rows):
    candidates=[r for r in rows if math.isfinite(r['validation']['rmse'])]
    if not candidates:raise ValueError('No finite validation RMSE')
    return min(candidates,key=lambda r:(r['validation']['rmse'],r['epoch']))


def inspect_run(root,path):
    rows=json.loads(path.read_text())
    if not rows:raise ValueError(f'Empty history: {path}')
    if len({r['epoch'] for r in rows})!=len(rows):raise ValueError(f'Duplicate epochs: {path}')
    seed=int(re.search(r'ensol_seed_(\d+)_history',path.name).group(1))
    metadata=path.with_name(path.name.replace('_history.json','_metrics.json'))
    old=json.loads(metadata.read_text()) if metadata.exists() else None
    # Warm-start experiments retained their initial model as a candidate.
    if old and old['best_epoch']==0 and not any(r['epoch']==0 for r in rows):
        rows=[{'epoch':0,'validation':old['validation'],'source':'saved initial validation metrics'}]+rows
    chosen=select_rmse(rows)
    checkpoints=[]
    for kind in ('best','latest'):
        checkpoint_path=path.with_name(f'ensol_seed_{seed}_{kind}.pt')
        if not checkpoint_path.exists():continue
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        checkpoints.append({'path':str(checkpoint_path.relative_to(root)), 'epoch':int(checkpoint['epoch']),
                            'matches_rmse_epoch':int(checkpoint['epoch'])==chosen['epoch']})
        del checkpoint
    return {'run':str(path.parent.relative_to(root/'artifacts')),'seed':seed,
            'history_path':str(path.relative_to(root)), 'history_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'training_epochs':max(r['epoch'] for r in rows),'candidate_epochs':[r['epoch'] for r in rows],
            'selection':'minimum finite validation RMSE, earliest epoch on exact ties',
            'rmse_selected_epoch':chosen['epoch'],'rmse_selected_validation':chosen['validation'],
            'previous_selected_epoch':old['best_epoch'] if old else None,
            'previous_selected_validation':old['validation'] if old else None,
            'checkpoint_available':any(c['matches_rmse_epoch'] for c in checkpoints),'checkpoints':checkpoints,
            'config':old.get('config',{}) if old else {}}


def grouped_comparison(root, records):
    index={(r['run'],r['seed']):r for r in records}
    groups={}
    for label,paths in {
        'No pretraining':{s:baseline_dir(root,s) for s in (42,43,44)},
        'Aqueous pretraining':{s:transfer_dir(root,s)/'finetuning' for s in (42,43,44)},
        'Solvation pretraining':{s:solvation_dir(root,s)/'finetuning' for s in (42,43,44)}}.items():
        members=[]
        for seed,path in paths.items():
            r=index[(str(path.relative_to(root/'artifacts')),seed)]
            for key,value in [('epochs',30),('learning_rate',1e-4),('batch_size',32),('parameter_count',4058121)]:
                if r['config'][key]!=value:raise ValueError(f'Unmatched setting {label}, {seed}, {key}')
            members.append(r)
        groups[label]={'seeds':[r['seed'] for r in members],
                       'members':[{'seed':r['seed'],'epoch':r['rmse_selected_epoch'],
                                   'validation':r['rmse_selected_validation'],'checkpoint_available':r['checkpoint_available']} for r in members],
                       'statistics':{k:{'mean':float(np.mean([r['rmse_selected_validation'][k] for r in members])),
                                         'sample_std':float(np.std([r['rmse_selected_validation'][k] for r in members],ddof=1))}
                                     for k in ('rmse','mae','spearman_r')},
                       'previous_mean_rmse':float(np.mean([r['previous_selected_validation']['rmse'] for r in members]))}
    pairs={}
    for left,right in [('Aqueous pretraining','No pretraining'),('Solvation pretraining','No pretraining'),('Solvation pretraining','Aqueous pretraining')]:
        delta=[a['validation']['rmse']-b['validation']['rmse'] for a,b in zip(groups[left]['members'],groups[right]['members'])]
        pairs[f'{left} minus {right}']={'deltas':delta,'mean':float(np.mean(delta)), 'sample_std':float(np.std(delta,ddof=1)),'wins':sum(d<0 for d in delta)}
    return groups,pairs


def main():
    root=Path(__file__).resolve().parents[1]
    output=root/'artifacts/rmse_reassessment';output.mkdir(parents=True,exist_ok=True)
    records=[inspect_run(root,p) for p in sorted((root/'artifacts').rglob('ensol_seed_*_history.json'))]
    groups,pairs=grouped_comparison(root,records)
    protocol={'primary_metric':'validation RMSE','direction':'minimize','tie_break':'earliest epoch',
              'secondary_metrics':['MAE at RMSE-selected epoch','Spearman at RMSE-selected epoch','NLL at RMSE-selected epoch'],
              'test_policy':'No new test evaluation during exploratory selection reassessment',
              'status':'Prospective rule for future runs; existing historical results are retained',
              'required_checkpoint_behavior':'Save best_validation_rmse checkpoint and resumable latest separately'}
    protocol['training_cli_flag']='--selection-metric rmse'
    write_json(output/'future_evaluation_protocol.json',protocol)
    write_json(output/'reassessment.json',{'selection_protocol':protocol,'runs':records,'matched_three_seed_groups':groups,
               'paired_rmse_comparisons':pairs,'test_evaluated':False})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for label,group in groups.items():
        axes[0].plot(group['seeds'],[r['validation']['rmse'] for r in group['members']],'.-',label=label,markersize=9)
    axes[0].set(xlabel='Training seed',ylabel='Validation RMSE (logS)',title='Matched 30 epoch pretraining comparisons',xticks=[42,43,44]);axes[0].legend(fontsize=8)
    recent=[r for r in records if r['run'] in ('ensol_solvation_transfer/finetuning','ensol_combined_transfer/finetuning','ensol_gentle_finetuning/finetuning','ensol_adamw_finetuning_wd_0p01/finetuning')]
    labels={'ensol_solvation_transfer/finetuning':'Solvation Adam','ensol_combined_transfer/finetuning':'Sequential pretraining','ensol_gentle_finetuning/finetuning':'Lower encoder LR','ensol_adamw_finetuning_wd_0p01/finetuning':'AdamW decay 0.01'}
    for i,r in enumerate(recent):
        axes[1].plot([r['previous_selected_validation']['rmse'],r['rmse_selected_validation']['rmse']],[i,i],'o-')
    axes[1].set(yticks=range(len(recent)),yticklabels=[labels[r['run']] for r in recent],xlabel='Validation RMSE (logS)',title='Seed 42: Spearman selection → RMSE selection')
    for axis in axes:axis.grid(alpha=.2)
    fig.tight_layout();figure=root/'outputs/ensol_rmse_reassessment.png';fig.savefig(figure,dpi=180);plt.close(fig)
    lines=['# Validation RMSE selection reassessment','',
           f'Retrospective validation analysis of {len(records)} saved EnSol training histories. Epoch selection now minimizes validation RMSE, with the earliest epoch used for exact ties. MAE, Spearman and NLL are taken from that same epoch; they are not independently optimized. Previously reported test results still belong to the original selected checkpoints and cannot be reassigned to these epochs.','',
           '## Matched pretraining comparison','',
           'The main comparison uses seeds 42, 43 and 44 with the same descriptor hybrid, 30-epoch budget, Adam learning rate 1e-4 and batch size 32. Auxiliary pretraining tasks and compute differ. Standard deviations describe initialization and training variation on one fixed solute split.','',
           '| Pretraining | Previous mean RMSE | RMSE selected mean ± sample SD | MAE at selected epoch |',
           '|---|---:|---:|---:|']
    for label,g in groups.items():
        st=g['statistics'];lines.append(f"| {label} | {g['previous_mean_rmse']:.4f} | {st['rmse']['mean']:.4f} ± {st['rmse']['sample_std']:.4f} | {st['mae']['mean']:.4f} |")
    lines+=['','| Comparison | Paired RMSE changes for seeds 42, 43, 44 | Mean change | Seeds improved |','|---|---|---:|---:|']
    for label,pair in pairs.items():lines.append(f"| {label} | {', '.join(f'{v:+.4f}' for v in pair['deltas'])} | {pair['mean']:+.4f} | {pair['wins']}/3 |")
    lines+=['','## Recent seed 42 pilots','','| Run | Previous epoch / RMSE | RMSE epoch / RMSE | MAE | Spearman | Checkpoint retained |','|---|---:|---:|---:|---:|---|']
    for r in recent:
        v=r['rmse_selected_validation'];lines.append(f"| {labels[r['run']]} | {r['previous_selected_epoch']} / {r['previous_selected_validation']['rmse']:.4f} | {r['rmse_selected_epoch']} / {v['rmse']:.4f} | {v['mae']:.4f} | {v['spearman_r']:.4f} | {'Yes' if r['checkpoint_available'] else 'No'} |")
    lines+=['','AdamW decay 0.01 and Adam are close in seed-42 minimum RMSE; this does not establish a reproducible optimizer improvement. The earlier decay-0.0001 run was numerically ineffective in float32 and is retained only as a historical control.','',
            '## Checkpoints and interpretation','',
            'Only retained best and latest checkpoint files were inspected. A matching epoch means the selected weights remain available; otherwise recovery requires rerunning the original training trajectory. A recorded validation minimum alone cannot produce predictions or an ensemble. No reruns or new test evaluations were launched.','',
            'Changing the criterion after examining many runs makes these results exploratory. Epoch-wise minima have validation selection bias. Different architecture budgets, training subsets and continued trajectories are listed separately below and must not be pooled as independent replicates. The warm-start distance controls include their saved initial epoch-zero validation result. Auxiliary pretraining histories and FASTSOLV ensemble metrics are excluded because they are different tasks or do not provide equivalent per-epoch EnSol histories.','',
            'The future protocol uses validation RMSE as the primary checkpoint criterion and saves the selected weights. The training command now supports `--selection-metric rmse`; use this flag in a separate run directory. Historical runners retain their Spearman default, and changing the metric while resuming an existing run is rejected.','',
            '## Complete history inventory','','| Run | Seed | Training epochs | RMSE epoch | Validation RMSE | MAE | Spearman | Checkpoint retained |','|---|---:|---:|---:|---:|---:|---:|---|']
    for r in records:
        v=r['rmse_selected_validation'];lines.append(f"| {r['run']} | {r['seed']} | {r['training_epochs']} | {r['rmse_selected_epoch']} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['spearman_r']:.4f} | {'Yes' if r['checkpoint_available'] else 'No'} |")
    lines+=['',f'![Validation comparisons]({figure})','',f'[Machine readable audit]({output/"reassessment.json"})','']
    report=root/'report/rmse_selection_reassessment.md';report.write_text('\n'.join(lines))
    print(json.dumps({'runs':len(records),'groups':groups,'paired_rmse_comparisons':pairs,'report':str(report)},indent=2))


if __name__=='__main__':main()
