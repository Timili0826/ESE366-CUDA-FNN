"""Run from project3. Sweep 1-D threads/block with fixed implementations."""
import csv
import os
import math
import statistics
import subprocess
from datetime import datetime
from pathlib import Path


def save_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent
    opt3 = root / '../project2/cuda_03_register_reuse/fnn_cuda_opt3'
    candidates = sorted(p for p in root.glob('outputs/p3_sa_selected_*/fnn_selected') if os.access(p, os.X_OK))
    if not opt3.is_file() or not candidates:
        raise SystemExit('Run from project3 with existing Opt3 and SA executables')
    implementations = [('Opt3', opt3.resolve()), ('SA', candidates[-1].resolve())]
    data = (root / '../data/mnist').resolve()
    out = root / 'outputs' / ('p3_architecture_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    summary, accuracy, measurements = [], [], []
    for name, executable in implementations:
        print(name, executable, flush=True)
    for batch in (16, 32, 64):
        for name, executable in implementations:
            for threads in (96, 128, 160):
                run_means, final_accuracy = [], []
                hits = {target: [] for target in (90, 92, 93, 95)}
                for run in (1, 2, 3):
                    folder = out / f'b{batch}_{name}_t{threads}_run{run}'
                    folder.mkdir()
                    args = [str(executable), str(data), '5', '0.01', str(batch),
                            str(folder / 'metrics'), str(threads), '16', 'targeted', 'on', '2']
                    print(f'Running B={batch} {name} threads={threads} run={run}/3', flush=True)
                    with (folder / 'run.log').open('w') as log:
                        result = subprocess.run(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        raise SystemExit('Execution failed. See ' + str(folder / 'run.log'))
                    with (folder / 'metrics/metrics.csv').open(newline='') as file:
                        rows = list(csv.DictReader(file))
                    if [int(row['epoch']) for row in rows] != [1, 2, 3, 4, 5]:
                        raise SystemExit('Incomplete epochs in ' + str(folder))
                    for row in rows:
                        values = [float(row[key]) for key in ('train_gpu_ms', 'eval_wall_s', 'val_accuracy')]
                        if not all(math.isfinite(value) for value in values) or min(values) < 0 or values[2] > 1:
                            raise SystemExit('Invalid metrics in ' + str(folder))
                    mean_ms = statistics.mean(float(row['train_gpu_ms']) for row in rows[1:])
                    run_means.append(mean_ms)
                    final_accuracy.append(float(rows[-1]['val_accuracy']))
                    for target in hits:
                        cumulative = 0.0
                        hit = None
                        for row in rows:
                            cumulative += float(row['train_gpu_ms']) / 1000 + float(row['eval_wall_s'])
                            if float(row['val_accuracy']) + 1e-12 >= target / 100:
                                hit = (int(row['epoch']), cumulative)
                                break
                        hits[target].append(hit)
                        measurements.append(dict(batch=batch, implementation=name, threads=threads,
                            run=run, target_percent=target, reached=int(hit is not None),
                            first_epoch=hit[0] if hit else '', train_eval_s=hit[1] if hit else '',
                            train_mean_ms=mean_ms, epoch5_val_accuracy=final_accuracy[-1],
                            source_metrics=str(folder / 'metrics/metrics.csv')))
                mean_ms = statistics.mean(run_means)
                summary.append(dict(batch=batch, implementation=name, threads=threads,
                    change_percent=(threads / 128 - 1) * 100, train_mean_ms=mean_ms,
                    run_min_ms=min(run_means), run_max_ms=max(run_means),
                    images_per_second=48000000 / mean_ms,
                    epoch5_val_accuracy=statistics.mean(final_accuracy)))
                for target, group in hits.items():
                    reached = [hit for hit in group if hit is not None]
                    accuracy.append(dict(batch=batch, implementation=name, threads=threads,
                        target_percent=target, runs_reached=len(reached), runs_total=3,
                        mean_first_epoch=statistics.mean(hit[0] for hit in reached) if len(reached) == 3 else '',
                        mean_train_eval_s=statistics.mean(hit[1] for hit in reached) if len(reached) == 3 else ''))
                save_csv(out / 'summary.csv', summary)
                save_csv(out / 'accuracy_targets.csv', accuracy)
                save_csv(out / 'per_run.csv', measurements)
                print(f'ARCH B={batch} {name} threads={threads}: {mean_ms:.3f} ms/epoch | '
                      f'val_acc={statistics.mean(final_accuracy):.4%}', flush=True)
    print('Completed. Send summary.csv and accuracy_targets.csv from', out, flush=True)


if __name__ == '__main__':
    main()
