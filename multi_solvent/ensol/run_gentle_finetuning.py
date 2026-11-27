"""Fixed seed-42 differential-learning-rate pilot from solvation pretraining."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ensol.run_hybrid_ensemble import write_json


def decay_suffix(weight_decay):
    return '' if weight_decay == 1e-4 else '_wd_' + format(weight_decay, 'g').replace('.', 'p')


def verify_float32_decay(learning_rate, weight_decay):
    """Verify the actual optimizer changes float32 weights with zero gradients."""
    import torch
    probe=torch.nn.Parameter(torch.tensor([1.,2.,0.01],dtype=torch.float32))
    before=probe.detach().clone()
    optimizer=torch.optim.AdamW([probe],lr=learning_rate,weight_decay=weight_decay)
    probe.grad=torch.zeros_like(probe);optimizer.step()
    if torch.equal(before,probe):
        raise ValueError('Weight decay has no effect at the configured float32 precision')
    return {'dtype':'float32','learning_rate':learning_rate,'weight_decay':weight_decay,
            'decay_factor_float32':float(torch.tensor(1-learning_rate*weight_decay,dtype=torch.float32)),
            'before':before.tolist(),'after':probe.detach().tolist(),'zero_gradient_weights_changed':True}


def plot_progress(root, output, adamw=False, weight_decay=1e-4):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    paths = [('Adam; no weight decay' if adamw else 'Uniform LR 1e-4', root/'artifacts/ensol_solvation_transfer/finetuning'),
             (f'AdamW; weight decay {weight_decay:g}' if adamw else 'Pretrained LR 1e-5; fresh LR 1e-4', output/'finetuning')]
    for label, directory in paths:
        path = directory/'ensol_seed_42_history.json'
        if not path.exists(): continue
        try: rows = json.loads(path.read_text())
        except json.JSONDecodeError: continue
        for axis, metric in zip(axes, ('rmse', 'spearman_r', 'nll')):
            axis.plot([r['epoch'] for r in rows], [r['validation'][metric] for r in rows], '.-', label=label, markersize=3)
        axes[0].plot([r['epoch'] for r in rows], [r['train_evaluation']['rmse'] for r in rows], '--', alpha=.6, label=label+' (training)')
    for axis, title in zip(axes, ('RMSE (logS)', 'Validation Spearman', 'Validation NLL')):
        axis.set(xlabel='Fine-tuning epoch', ylabel=title, xlim=(1,30)); axis.grid(alpha=.2); axis.legend(fontsize=7,frameon=False)
    fig.suptitle('Solvation-pretrained EnSol: '+('AdamW regularization' if adamw else 'gentler fine-tuning')+', seed 42')
    fig.tight_layout()
    filename='ensol_adamw_finetuning'+decay_suffix(weight_decay)+'_learning_curves.png' if adamw else 'ensol_gentle_finetuning_learning_curves.png'
    path=root/'outputs'/filename; temporary=path.with_suffix('.tmp.png')
    fig.savefig(temporary,dpi=170);os.replace(temporary,path);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adamw',action='store_true',help='Run uniform-LR AdamW weight-decay control instead')
    parser.add_argument('--weight-decay',type=float,default=1e-4)
    args=parser.parse_args();adamw=args.adamw;weight_decay=args.weight_decay
    if not 0 < weight_decay < float('inf') or (not adamw and weight_decay != 1e-4):
        raise ValueError('Specify positive finite weight decay with --adamw')
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    output=root/'artifacts'/('ensol_adamw_finetuning'+decay_suffix(weight_decay) if adamw else 'ensol_gentle_finetuning');output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=root/'artifacts/ensol_solvation_transfer/pretraining/paired_encoder.pt'
    protocol={'seed':42,'epochs':30,'pretrained_lr':1e-5,'fresh_lr':1e-4,'optimizer':'Adam',
              'batch_size':32,'cpu_threads':6,'selection':'Validation Spearman','loss':'Gaussian mixture NLL',
              'test_evaluated':False,'initialization':'Existing solvation pretraining; matched fresh remaining modules',
              'input_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (source,root/'data/processed/dataset.csv.gz',root/'data/processed/mordred_2d.csv')}}
    if adamw:
        protocol.update(pretrained_lr=1e-4,optimizer='AdamW',weight_decay=weight_decay,
                        decay_scope='All trainable parameters including biases; PyTorch AdamW decoupled decay')
    p=output/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Protocol changed on resume')
    write_json(p,protocol)
    if adamw:
        write_json(output/'float32_decay_audit.json',verify_float32_decay(1e-4,weight_decay))
    status={'stage':'starting','runner_pid':os.getpid(),'seed':42,'test_evaluated':False}
    status_path=output/'experiment_status.json';write_json(status_path,status)
    directory=output/'finetuning';directory.mkdir(exist_ok=True)
    command=[sys.executable,'-u','-m','ensol.train','--descriptor-hybrid','--validation-only',
             '--solvation-pretrained-pair',str(source),'--epochs','30','--seed','42','--cpu-threads','6',
             '--device','cpu','--learning-rate','0.0001',
             '--log-training-evaluation','--output-dir',str(directory)]
    command += ['--optimizer','adamw','--weight-decay',str(weight_decay)] if adamw else ['--pretrained-learning-rate','0.00001']
    write_json(directory/'command.json',command);plot_progress(root,output,adamw,weight_decay)
    if not (directory/'ensol_seed_42_metrics.json').exists():
        with (directory/'training.log').open('a') as log:
            child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            status.update(stage='finetuning',pid=child.pid,completed_epoch=0);write_json(status_path,status)
            previous=None
            while child.poll() is None:
                p=directory/'ensol_seed_42_history.json'
                if p.exists() and p.stat().st_mtime_ns!=previous:
                    try:rows=json.loads(p.read_text())
                    except json.JSONDecodeError:time.sleep(2);continue
                    previous=p.stat().st_mtime_ns
                    status.update(completed_epoch=rows[-1]['epoch'],validation=rows[-1]['validation'])
                    write_json(status_path,status);plot_progress(root,output,adamw,weight_decay);print(json.dumps(status),flush=True)
                time.sleep(10)
        if child.returncode:
            status.update(stage='failed',returncode=child.returncode);write_json(status_path,status);raise SystemExit(child.returncode)
    baseline=json.loads((root/'artifacts/ensol_solvation_transfer/finetuning/ensol_seed_42_metrics.json').read_text())
    result=json.loads((directory/'ensol_seed_42_metrics.json').read_text())
    for arm in (baseline,result):
        for key,value in [('seed',42),('epochs',30),('learning_rate',1e-4),('batch_size',32),('parameter_count',4058121)]:
            if arm['config'][key]!=value:raise ValueError(f'Control mismatch: {key}')
    if adamw:
        if (result['config']['optimizer']!='adamw' or result['config']['weight_decay']!=weight_decay or
                result['config']['pretrained_learning_rate'] is not None):raise ValueError('Incorrect AdamW settings')
        if baseline['config'].get('optimizer','adam')!='adam' or baseline['config'].get('weight_decay',0.)!=0:
            raise ValueError('Incorrect Adam control settings')
    elif result['config']['pretrained_learning_rate']!=1e-5:raise ValueError('Incorrect pretrained learning rate')
    if baseline['pretraining']['path']!=result['pretraining']['path']:raise ValueError('Source checkpoints differ')
    comparison={'seed':42,'test_evaluated':False,'models':{label:{'best_epoch':r['best_epoch'],'validation':r['validation']}
                 for label,r in [('adam' if adamw else 'uniform_lr',baseline),('adamw' if adamw else 'differential_lr',result)]},
                'delta_adamw_minus_adam' if adamw else 'delta_gentle_minus_uniform':{k:result['validation'][k]-baseline['validation'][k] for k in ('rmse','mae','spearman_r','nll')}}
    write_json(output/'comparison.json',comparison)
    lines=['# Gentler fine-tuning pilot','','Seed 42; identical solvation source, dataset split, architecture, batch size and 30-epoch budget. Adam uses 1e-5 for the six pretrained graph/attention modules and 1e-4 for all fresh modules. The control uses 1e-4 throughout. Checkpoints are selected by validation Spearman; no new test evaluation.','',
           '| Method | Selected epoch | Validation RMSE | MAE | Spearman | NLL |','|---|---:|---:|---:|---:|---:|']
    if adamw:
        lines[0]='# AdamW regularization pilot'
        lines[2]=f'Seed 42; identical solvation source, dataset split, architecture, batch size and 30-epoch budget. AdamW applies decoupled weight decay {weight_decay:g} to all trainable parameters, including biases, with uniform learning rate 1e-4. The control uses Adam at 1e-4 without decay. Other optimizer defaults are unchanged. Checkpoints are selected by validation Spearman; no new test evaluation.'
    for label,r in comparison['models'].items():
        v=r['validation'];lines.append(f"| {label} | {r['best_epoch']} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['spearman_r']:.4f} | {v['nll']:.4f} |")
    lines+=['','One exploratory seed cannot establish consistent improvement or isolate the cause of any effect.',
            '',f"![Learning curves]({root/'outputs'/('ensol_adamw_finetuning'+decay_suffix(weight_decay)+'_learning_curves.png' if adamw else 'ensol_gentle_finetuning_learning_curves.png')})",'']
    (root/'report'/('adamw_finetuning'+decay_suffix(weight_decay)+'_pilot.md' if adamw else 'gentle_finetuning_pilot.md')).write_text('\n'.join(lines))
    status.update(stage='complete',completed_epoch=30,best_epoch=result['best_epoch'],validation=result['validation']);status.pop('pid',None)
    write_json(status_path,status);plot_progress(root,output,adamw,weight_decay);print(json.dumps(comparison,indent=2),flush=True)


if __name__=='__main__':main()
