"""Seed-42 sequential solvation -> aqueous -> BigSolDB pilot, validation only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ensol.run_hybrid_ensemble import write_json


def plot_progress(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    aux = output/'pretraining/history.json'
    if aux.exists():
        rows = json.loads(aux.read_text())
        for key, label in [('train_evaluation', 'Training'), ('validation', 'Validation')]:
            axes[0].plot([r['epoch'] for r in rows], [r[key]['rmse'] for r in rows], '.-', label=label)
    axes[0].set(title='Aqueous adaptation after solvation', xlabel='Auxiliary epoch', ylabel='RMSE (logS)')
    for label, directory in controls(root, output).items():
        path = directory/'ensol_seed_42_history.json'
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        for axis, metric in zip(axes[1:], ('rmse', 'spearman_r')):
            axis.plot([r['epoch'] for r in rows], [r['validation'][metric] for r in rows], '.-', label=label, markersize=3)
    for axis, metric in zip(axes[1:], ('RMSE (logS)', 'Spearman')):
        axis.set(title='BigSolDB validation', xlabel='Fine-tuning epoch', ylabel=metric, xlim=(1, 30))
    for axis in axes:
        axis.grid(alpha=.2); axis.legend(fontsize=8, frameon=False)
    fig.suptitle('Sequential pretraining pilot — seed 42, validation only')
    fig.tight_layout()
    path = root/'outputs/ensol_combined_transfer_learning_curves.png'
    temporary = path.with_suffix('.tmp.png')
    fig.savefig(temporary, dpi=170); os.replace(temporary, path); plt.close(fig)


def controls(root, output):
    return {'No pretraining': root/'artifacts/ensol_hybrid',
            'Aqueous only': root/'artifacts/ensol_aqueous_transfer/finetuning',
            'Solvation only': root/'artifacts/ensol_solvation_transfer/finetuning',
            'Solvation then aqueous': output/'finetuning'}


def main():
    root = Path(__file__).resolve().parents[1]; os.chdir(root)
    output = root/'artifacts/ensol_combined_transfer'; output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output/'runner.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = root/'artifacts/ensol_solvation_transfer/pretraining/paired_encoder.pt'
    paths = [source, root/'data/pretraining/aqueous_pilot/dataset.csv.gz',
             root/'data/processed/dataset.csv.gz', root/'data/processed/mordred_2d.csv']
    protocol = {'seed': 42, 'sequence': 'Existing solvation checkpoint -> aqueous solute adaptation -> full BigSolDB fine-tuning',
                'aqueous_max_epochs': 20, 'aqueous_patience': 5, 'aqueous_loss': 'Huber delta=1',
                'aqueous_selection': 'Auxiliary validation RMSE', 'finetuning_epochs': 30,
                'finetuning_selection': 'Validation Spearman', 'finetuning_loss': 'Mixture NLL',
                'optimizer': 'Fresh Adam at each new stage', 'lr': 1e-4, 'batch_size': 32, 'cpu_threads': 6,
                'retained_from_solvation': ['solvent_embedding', 'solvent_encoder', 'solute_to_solvent', 'solvent_to_solute'],
                'test_evaluated': False, 'input_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    p = output/'protocol.json'
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError('Combined protocol changed on resume')
    write_json(p, protocol)
    status = {'stage': 'starting', 'seed': 42, 'runner_pid': os.getpid(), 'test_evaluated': False}
    status_path = output/'experiment_status.json'; write_json(status_path, status)
    stages = [('pretraining', [sys.executable, '-u', '-m', 'pretraining.train_aqueous', '--seed', '42',
                              '--solvation-pretrained-pair', str(source), '--output-dir', str(output/'pretraining')],
               'history.json', 'metrics.json'),
              ('finetuning', [sys.executable, '-u', '-m', 'ensol.train', '--descriptor-hybrid', '--validation-only',
                              '--solvation-pretrained-pair', str(output/'pretraining/paired_encoder.pt'),
                              '--epochs', '30', '--seed', '42', '--cpu-threads', '6', '--device', 'cpu',
                              '--log-training-evaluation', '--output-dir', str(output/'finetuning')],
               'ensol_seed_42_history.json', 'ensol_seed_42_metrics.json')]
    plot_progress(root, output)
    for stage, command, history_name, metrics_name in stages:
        directory = output/stage; directory.mkdir(exist_ok=True)
        if (directory/metrics_name).exists():
            continue
        write_json(directory/'command.json', command)
        with (directory/'training.log').open('a') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=root)
            status.update(stage=stage, pid=child.pid, completed_epoch=0); status.pop('validation', None)
            write_json(status_path, status)
            previous = None
            while child.poll() is None:
                path = directory/history_name
                if path.exists() and path.stat().st_mtime_ns != previous:
                    try: history = json.loads(path.read_text())
                    except json.JSONDecodeError: time.sleep(2); continue
                    previous = path.stat().st_mtime_ns
                    status.update(completed_epoch=history[-1]['epoch'], validation=history[-1]['validation'])
                    write_json(status_path, status); plot_progress(root, output)
                    print(json.dumps(status), flush=True)
                time.sleep(10)
        if child.returncode:
            status.update(stage='failed', failed_stage=stage, returncode=child.returncode)
            write_json(status_path, status); raise SystemExit(child.returncode)
        plot_progress(root, output)
    results = {}
    for label, directory in controls(root, output).items():
        result = json.loads((directory/'ensol_seed_42_metrics.json').read_text())
        for key, value in [('seed', 42), ('epochs', 30), ('parameter_count', 4058121), ('learning_rate', 1e-4), ('batch_size', 32)]:
            if result['config'][key] != value: raise ValueError(f'Mismatched control: {label} {key}')
        results[label] = {'best_epoch': result['best_epoch'], 'validation': result['validation']}
    write_json(output/'comparison.json', {'models': results, 'protocol': protocol})
    lines = ['# Sequential solvation and aqueous pretraining pilot', '',
             'Seed 42 only; checkpoints selected by validation Spearman. Solvation pretraining is reused, aqueous adaptation trains only the solute modules and a disposable scalar head, and all modules are subsequently fine-tuned on BigSolDB. The solvent encoder and cross-attention weights are retained from solvation at the start of fine-tuning. No new test evaluation.', '',
             '| Method | Selected epoch | Validation RMSE | MAE | Spearman |', '|---|---:|---:|---:|---:|']
    for label, result in results.items():
        v = result['validation']
        lines.append(f"| {label} | {result['best_epoch']} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['spearman_r']:.4f} |")
    lines += ['', 'This is an exploratory one-seed comparison with additional supervised training. It does not establish a consistent benefit. Auxiliary molecular overlap across the two pretraining tasks is allowed; the existing BigSolDB validation/test exclusions and aqueous train/validation split are retained.', '',
              f"![Learning curves]({root/'outputs/ensol_combined_transfer_learning_curves.png'})", '']
    (root/'report/combined_transfer_pilot.md').write_text('\n'.join(lines))
    status.update(stage='complete', completed_epoch=30, validation=results['Solvation then aqueous']['validation'])
    status.pop('pid', None); write_json(status_path, status)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
