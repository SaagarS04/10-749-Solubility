"""Validation-only control: freeze the same solvation-pretrained paired encoder."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ensol.run_hybrid_ensemble import write_json


def plot_curves(root,adapters=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output=root/('artifacts/ensol_adapter_solvation' if adapters else 'artifacts/ensol_frozen_solvation')
    rows=[('Full fine-tuning',root/'artifacts/ensol_solvation_transfer/finetuning', 'tab:orange'),
          ('Residual adapters' if adapters else 'Frozen paired encoder',output,'tab:blue')]
    if adapters:rows.insert(1,('Frozen control',root/'artifacts/ensol_frozen_solvation','tab:green'))
    fig,axes=plt.subplots(1,3,figsize=(14,4.3))
    for label,directory,color in rows:
        path=directory/'ensol_seed_42_history.json'
        if not path.exists():continue
        try:history=json.loads(path.read_text())
        except json.JSONDecodeError:continue
        for axis,metric in zip(axes,('rmse','mae','spearman_r')):
            axis.plot([r['epoch'] for r in history],[r['validation'][metric] for r in history],
                      '.-',label=label,color=color,markersize=3)
    for axis,title in zip(axes,('Validation RMSE','Validation MAE','Validation Spearman')):
        axis.set(title=title,xlabel='Fine-tuning epoch',xlim=(1,30));axis.grid(alpha=.2)
        axis.legend(frameon=False,fontsize=8)
    fig.suptitle('Same solvation initialization — '+('residual adapter comparison' if adapters else 'full versus frozen fine-tuning')+', seed 42')
    fig.tight_layout()
    path=root/'outputs'/('ensol_adapter_solvation_learning_curves.png' if adapters else 'ensol_frozen_solvation_learning_curves.png');temporary=path.with_suffix('.tmp.png')
    fig.savefig(temporary,dpi=170);os.replace(temporary,path);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--adapters',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    output=root/('artifacts/ensol_adapter_solvation' if args.adapters else 'artifacts/ensol_frozen_solvation');output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=root/'artifacts/ensol_solvation_transfer/pretraining/paired_encoder.pt'
    protocol={'seed':42,'epochs':30,'lr':1e-4,'batch_size':32,'cpu_threads':6,
              'selection':'validation Spearman','objective':'3-component Gaussian mixture NLL',
              'total_parameters':4058121,'trainable_parameters':822537,'test_evaluated':False,
              'frozen':'Both molecular embeddings, both cross-attention directions, both AttentiveFP encoders and pooling',
              'trainable':'Temperature FiLM, both descriptor MLPs, solubility mixture head',
              'cached_features':'Paired graph embeddings before FiLM, no labels, train/validation inputs only',
              'sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                  source,root/'data/processed/dataset.csv.gz',root/'data/processed/mordred_2d.csv')}}
    if args.adapters:
        protocol.update(total_parameters=4091465,trainable_parameters=855881,adapter_bottleneck=32,
                        adapter_parameters=33344,adapter_position='After pooled graph vectors, before FiLM and head',
                        adapter_initialization='Zero output projection; existing weights and RNG unchanged')
        import shutil
        cache=root/'artifacts/ensol_frozen_solvation/frozen_pairs.pt'
        protocol['source_cache_sha256']=hashlib.sha256(cache.read_bytes()).hexdigest()
        if not (output/'frozen_pairs.pt').exists():
            shutil.copyfile(cache,output/'frozen_pairs.pt.tmp')
            os.replace(output/'frozen_pairs.pt.tmp',output/'frozen_pairs.pt')
    path=output/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise ValueError('Frozen comparison protocol changed on resume')
    write_json(path,protocol)
    status_path=output/'experiment_status.json'
    status={'stage':'starting','runner_pid':os.getpid(),'seed':42,'target_epochs':30,'test_evaluated':False}
    write_json(status_path,status);plot_curves(root,args.adapters)
    command=[sys.executable,'-u','-m','ensol.train','--descriptor-hybrid','--solvation-pretrained-pair',str(source),
             '--freeze-solvation-pair','--validation-only','--epochs','30','--seed','42','--cpu-threads','6',
             '--device','cpu','--log-training-evaluation','--output-dir',str(output)]
    if args.adapters:command.extend(['--residual-adapters','--adapter-bottleneck','32'])
    write_json(output/'command.json',command)
    with (output/'training.log').open('a') as log:
        child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        status.update(stage='training',pid=child.pid,completed_epoch=0);write_json(status_path,status)
        previous=None
        while child.poll() is None:
            path=output/'ensol_seed_42_history.json'
            if path.exists() and path.stat().st_mtime_ns!=previous:
                try:h=json.loads(path.read_text())
                except json.JSONDecodeError:time.sleep(2);continue
                previous=path.stat().st_mtime_ns
                status.update(completed_epoch=h[-1]['epoch'],validation=h[-1]['validation'])
                write_json(status_path,status);plot_curves(root,args.adapters)
                print(json.dumps(h[-1]),flush=True)
            time.sleep(10)
    if child.returncode:
        status.update(stage='failed',returncode=child.returncode);write_json(status_path,status)
        raise SystemExit(child.returncode)
    frozen=json.loads((output/'ensol_seed_42_metrics.json').read_text())
    full=json.loads((root/'artifacts/ensol_solvation_transfer/finetuning/ensol_seed_42_metrics.json').read_text())
    audit=json.loads((output/'frozen_weight_audit.json').read_text())
    if not audit['unchanged_after_training']:raise ValueError('Frozen-weight audit failed')
    import torch
    full_latest=torch.load(root/'artifacts/ensol_solvation_transfer/finetuning/ensol_seed_42_latest.pt',map_location='cpu',weights_only=False)
    frozen_latest=torch.load(output/'ensol_seed_42_latest.pt',map_location='cpu',weights_only=False)
    audit['end_of_training_torch_rng_matches_full_control']=torch.equal(full_latest['torch_rng_state'],frozen_latest['torch_rng_state'])
    del full_latest,frozen_latest
    write_json(output/'comparison_reproducibility.json',audit)
    arm_key='adapters' if args.adapters else 'frozen_pair'
    comparison={'seed':42,'test_evaluated':False,'full_fine_tuning':{'best_epoch':full['best_epoch'],'validation':full['validation'],'trainable_parameters':4058121},
                arm_key:{'best_epoch':frozen['best_epoch'],'validation':frozen['validation'],'trainable_parameters':855881 if args.adapters else 822537},
                ('delta_adapter_minus_full' if args.adapters else 'delta_frozen_minus_full'):{k:frozen['validation'][k]-full['validation'][k] for k in ('rmse','mae','spearman_r','nll')},
                'checks':audit,'note':'One seed; same pretrained initialization, downstream objective, optimizer settings, data split and budget. Frozen representations numerically checked against direct predictions.'}
    if args.adapters:
        control=json.loads((root/'artifacts/ensol_frozen_solvation/comparison.json').read_text())['frozen_pair']
        comparison['frozen_control']=control
        comparison['delta_adapter_minus_frozen']={k:frozen['validation'][k]-control['validation'][k] for k in ('rmse','mae','spearman_r','nll')}
        comparison['adapter_initialization']=json.loads((output/'adapter_initialization_audit.json').read_text())
    write_json(output/'comparison.json',comparison)
    report=['# '+('Residual adapter comparison' if args.adapters else 'Frozen solvation encoder comparison'),'',
            'This seed-42 control compares full fine-tuning with freezing the same solvation-pretrained paired graph modules. '
            'Both use the same downstream initialization, data split, loss, optimizer settings and 30-epoch budget. '
            'Checkpoints are selected by validation Spearman. No new test evaluation was performed.','',
            '| Method | Trainable parameters | Selected epoch | Validation RMSE | Validation MAE | Validation Spearman |',
            '|---|---:|---:|---:|---:|---:|']
    if args.adapters:
        report[2]='This seed-42 control adds zero-initialized residual adapters to the pooled representations of the frozen paired encoder. It compares against the frozen control and full fine-tuning from the same solvation-pretrained checkpoint. Downstream initialization, loss, optimizer settings, data split and 30-epoch budget remain matched. Checkpoints are selected by validation Spearman. No new test evaluation was performed.'
    report_arms=[('Full fine-tuning',comparison['full_fine_tuning'])]
    if args.adapters:report_arms.append(('Frozen control',comparison['frozen_control']))
    report_arms.append(('Residual adapters' if args.adapters else 'Frozen paired encoder',comparison[arm_key]))
    for label,arm in report_arms:
        v=arm['validation']
        report.append(f"| {label} | {arm['trainable_parameters']:,} | {arm['best_epoch']} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['spearman_r']:.4f} |")
    report+=['','Paired graph weights were verified unchanged after training. Cached predictions were numerically checked against direct graph evaluation. '
             'This is one seed on one split; a difference is not by itself evidence of a general gain.', '',
             f"![Learning curves]({root/'outputs'/('ensol_adapter_solvation_learning_curves.png' if args.adapters else 'ensol_frozen_solvation_learning_curves.png')})",'',
             f"[Full results]({output/'comparison.json'})",'']
    if args.adapters:report.extend(['The adapters act on the pooled solute and solvent vectors, not inside message-passing layers. Each uses 256 to 32 to 256 dimensions with a residual connection and a zero-initialized output. Both adapters add 33,344 parameters; the original downstream heads also train.',''])
    (root/'report'/('adapter_solvation_comparison.md' if args.adapters else 'frozen_solvation_comparison.md')).write_text('\n'.join(report))
    status.update(stage='complete',completed_epoch=30,best_epoch=frozen['best_epoch'],validation=frozen['validation'])
    status.pop('pid',None);write_json(status_path,status);plot_curves(root,args.adapters)
    print(json.dumps(comparison,indent=2),flush=True)


if __name__=='__main__':main()
