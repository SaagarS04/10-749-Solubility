"""Run a fixed solvation-pretraining pilot and validation-only solubility fine-tuning."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ensol.run_hybrid_ensemble import write_json


def plot_progress(root,seed=42,output=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = output or root / "artifacts/ensol_solvation_transfer"
    def read(path):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            return []
    aux = read(output / "pretraining/history.json")
    fine = read(output / 'finetuning' / f'ensol_seed_{seed}_history.json')
    scratch_dir=root/'artifacts/ensol_hybrid' if seed==42 else root/'artifacts/ensol_hybrid_ensemble'/f'seed_{seed}'
    aqueous_dir=root/'artifacts/ensol_aqueous_transfer' if seed==42 else root/'artifacts/ensol_aqueous_replication'/f'seed_{seed}'
    scratch = read(scratch_dir/f'ensol_seed_{seed}_history.json')
    aqueous = read(aqueous_dir/'finetuning'/f'ensol_seed_{seed}_history.json')
    fig,axes = plt.subplots(1,3,figsize=(15,4.5))
    axes[0].plot([r['epoch'] for r in aux],[r['validation']['rmse_kcal_mol'] for r in aux],'.-',label='Solvation validation')
    axes[0].set(title='CombiSolv-QM pretraining',xlabel='Pretraining epoch',ylabel='RMSE (kcal/mol)')
    for rows,label,color in ((scratch,'No pretraining','tab:orange'),(aqueous,'Aqueous pretraining','tab:green'),(fine,'Solvation pretraining','tab:blue')):
        for axis,metric in zip(axes[1:],('rmse','spearman_r')):
            axis.plot([r['epoch'] for r in rows],[r['validation'][metric] for r in rows],'.-',label=label,color=color,markersize=3)
    axes[1].set(title='BigSolDB validation error',xlabel='Fine-tuning epoch',ylabel='RMSE (logS)',xlim=(1,30))
    axes[2].set(title='BigSolDB validation ranking',xlabel='Fine-tuning epoch',ylabel='Spearman correlation',xlim=(1,30))
    for axis in axes:
        axis.grid(alpha=.2);axis.legend(frameon=False,fontsize=8)
    fig.suptitle(f'Solvation transfer pilot — seed {seed}, validation only')
    fig.tight_layout()
    filename='ensol_solvation_transfer_learning_curves.png' if seed==42 else f'ensol_solvation_transfer_seed_{seed}_learning_curves.png'
    path=root/'outputs'/filename;temporary=path.with_suffix('.tmp.png')
    fig.savefig(temporary,dpi=170);os.replace(temporary,path);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    output=args.output_dir or (root/'artifacts/ensol_solvation_transfer' if args.seed==42
                              else root/'artifacts/ensol_solvation_replication'/f'seed_{args.seed}')
    output=output.resolve();output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=root/'data/pretraining/solvation_pilot/manifest.json'
    if not manifest.exists():raise ValueError('Prepared solvation data required')
    protocol={'seed':args.seed,'pretraining_max_epochs':5,'pretraining_patience':2,'pretraining_selection':'auxiliary validation RMSE in kcal/mol',
              'pretraining_loss':'MSE on targets standardized with training-only mean and std',
              'pretraining_modules':'Both embeddings, both AttentiveFP encoders including pooling, both cross-attention directions; no FiLM/descriptors/solubility head',
              'finetuning_epochs':30,'finetuning_selection':'validation Spearman','lr':1e-4,'batch_size':32,'cpu_threads':6,
              'test_evaluated':False,'pretraining_checkpoint_interval_batches':1000,
              'input_sha256':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in (
                  'data/pretraining/solvation_pilot/dataset.csv.gz','data/processed/dataset.csv.gz','data/processed/mordred_2d.csv')}}
    p=output/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Protocol changed on resume')
    write_json(p,protocol)
    status_path=output/'experiment_status.json'
    status={'stage':'starting','runner_pid':os.getpid(),'seed':args.seed,'test_evaluated':False}
    write_json(status_path,status)
    stages=[('pretraining',[sys.executable,'-u','-m','pretraining.train_solvation','--seed',str(args.seed),
                           '--output-dir',str(output/'pretraining')],'history.json','metrics.json'),
            ('finetuning',[sys.executable,'-u','-m','ensol.train','--descriptor-hybrid','--validation-only',
             '--solvation-pretrained-pair',str(output/'pretraining/paired_encoder.pt'),'--epochs','30','--seed',str(args.seed),
             '--cpu-threads','6','--device','cpu','--log-training-evaluation','--output-dir',str(output/'finetuning')],
             f'ensol_seed_{args.seed}_history.json',f'ensol_seed_{args.seed}_metrics.json')]
    for stage,command,history_name,metrics_name in stages:
        directory=output/stage;directory.mkdir(exist_ok=True)
        if (directory/metrics_name).exists():continue
        print(f'Starting {stage}',flush=True);write_json(directory/'command.json',command)
        with (directory/'training.log').open('a') as log:
            child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            status.update(stage=stage,pid=child.pid,completed_epoch=0)
            status.pop('pretraining_progress',None);write_json(status_path,status)
            previous=None
            while child.poll() is None:
                path=directory/history_name
                if path.exists() and path.stat().st_mtime_ns!=previous:
                    try:h=json.loads(path.read_text())
                    except json.JSONDecodeError:time.sleep(2);continue
                    previous=path.stat().st_mtime_ns
                    status.update(completed_epoch=h[-1]['epoch'],validation=h[-1]['validation'])
                    plot_progress(root,args.seed,output)
                    print(json.dumps({'stage':stage,'epoch':h[-1]['epoch'],'validation':h[-1]['validation']}),flush=True)
                progress=directory/'progress.json'
                if stage=='pretraining' and progress.exists():status['pretraining_progress']=json.loads(progress.read_text())
                write_json(status_path,status);time.sleep(15)
        if child.returncode:
            status.update(stage='failed',failed_stage=stage,returncode=child.returncode);write_json(status_path,status)
            raise SystemExit(child.returncode)
        plot_progress(root,args.seed,output)
    controls={}
    scratch_dir=root/'artifacts/ensol_hybrid' if args.seed==42 else root/'artifacts/ensol_hybrid_ensemble'/f'seed_{args.seed}'
    aqueous_dir=root/'artifacts/ensol_aqueous_transfer' if args.seed==42 else root/'artifacts/ensol_aqueous_replication'/f'seed_{args.seed}'
    for label,path in [('no_pretraining',scratch_dir/f'ensol_seed_{args.seed}_metrics.json'),
                       ('aqueous_pretraining',aqueous_dir/'finetuning'/f'ensol_seed_{args.seed}_metrics.json'),
                       ('solvation_pretraining',output/'finetuning'/f'ensol_seed_{args.seed}_metrics.json')]:
        result=json.loads((root/path).read_text());controls[label]={'best_epoch':result['best_epoch'],'validation':result['validation']}
    comparison={'seed':args.seed,'test_evaluated':False,'models':controls,
                'pretraining':json.loads((output/'pretraining/metrics.json').read_text()),
                'note':'Different auxiliary tasks and pretraining budgets; downstream architecture and fine-tuning settings fixed. One-seed pilot; assess main validation rather than auxiliary error.'}
    write_json(output/'comparison.json',comparison)
    best=controls['solvation_pretraining'];status.update(stage='complete',completed_epoch=30,best_epoch=best['best_epoch'],validation=best['validation'])
    status.pop('pid',None);status.pop('pretraining_progress',None);write_json(status_path,status);plot_progress(root,args.seed,output)
    print(json.dumps(comparison,indent=2),flush=True)


if __name__=='__main__':main()
