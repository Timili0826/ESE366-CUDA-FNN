"""Run from project3. Compare batch 16 and 64 using existing executables."""
import csv
import os
import statistics
import subprocess
from datetime import datetime
from pathlib import Path


def latest_executable(root, pattern):
    paths = sorted(p for p in root.glob(pattern) if p.is_file() and os.access(p, os.X_OK))
    if not paths:
        raise SystemExit(f'Missing executable matching {pattern}')
    return paths[-1].resolve()


def main():
    root = Path(__file__).resolve().parent
    opt3 = root / '../project2/cuda_03_register_reuse' / 'fnn_cuda_opt3'
    if not opt3.is_file():
        raise SystemExit('Run from project3 containing cuda_opt3/')
    cpu = latest_executable(root, 'outputs/p3_cpu_reference_*/fnn_cpu_timed')
    hybrid = latest_executable(root, 'outputs/p3_sa_selected_*/fnn_selected')
    data = (root / '../data/mnist').resolve()
    out = root / 'outputs' / ('p3_matrix_sizes_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    print('CPU:', cpu, flush=True)
    print('SA:', hybrid, flush=True)
    summaries = []
    for batch in (16, 64):
        for name, executable in [('CPU', cpu), ('Opt3', opt3.resolve()), ('SA', hybrid)]:
            means, accuracies = [], []
            for run in (1, 2, 3):
                run_dir = out / f'batch{batch}_{name}_run{run}'
                run_dir.mkdir()
                args = [str(executable), str(data), '5', '0.01', str(batch)]
                if name == 'CPU':
                    (run_dir / 'outputs').mkdir()
                    metrics = run_dir / 'outputs' / 'metrics.csv'
                    time_column = 'train_wall_ms'
                else:
                    args += [str(run_dir / 'metrics'), '128', '16', 'targeted', 'on', '2']
                    metrics = run_dir / 'metrics' / 'metrics.csv'
                    time_column = 'train_gpu_ms'
                print(f'Running batch={batch} {name} run={run}/3', flush=True)
                with (run_dir / 'run.log').open('w') as log:
                    result = subprocess.run(args, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise SystemExit((run_dir / 'run.log').read_text())
                with metrics.open(newline='') as file:
                    rows = list(csv.DictReader(file))
                if [int(r['epoch']) for r in rows] != [1, 2, 3, 4, 5]:
                    raise SystemExit(f'Incomplete data: {metrics}')
                means.append(statistics.mean(float(r[time_column]) for r in rows[1:]))
                accuracies.append(float(rows[-1]['val_accuracy']))
            mean = statistics.mean(means)
            row = {'batch': batch, 'implementation': name, 'runs': 3,
                   'batches_per_epoch': 48000 // batch,
                   'train_mean_ms': mean, 'train_run_min_ms': min(means),
                   'train_run_max_ms': max(means), 'images_per_second': 48000 * 1000 / mean,
                   'epoch5_val_accuracy': statistics.mean(accuracies),
                   'epoch5_val_accuracy_min': min(accuracies),
                   'epoch5_val_accuracy_max': max(accuracies)}
            summaries.append(row)
            with (out / 'summary.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(summaries)
            print(f"RESULT batch={batch} {name}: {mean:.3f} ms/epoch | "
                  f"{row['images_per_second']:.1f} images/s | "
                  f"val_acc={row['epoch5_val_accuracy']:.4%}", flush=True)
    print('All measurements completed. Summary:', out / 'summary.csv', flush=True)


if __name__ == '__main__':
    main()
