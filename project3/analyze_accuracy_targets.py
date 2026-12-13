"""Retrospective time-to-validation-accuracy analysis. Run from project3."""
import csv
import statistics
from datetime import datetime
from pathlib import Path


def latest(root, pattern):
    matches = sorted(p for p in root.glob(pattern) if p.is_dir())
    if not matches:
        raise SystemExit('Missing results directory: ' + pattern)
    return matches[-1]


def main():
    root = Path(__file__).resolve().parent
    output = root / 'outputs'
    matrix = latest(output, 'p3_matrix_sizes_*')
    batch32 = {
        'CPU': latest(output, 'p3_cpu_reference_*'),
        'Opt3': latest(output, 'p3_a1_*'),
        'SA': latest(output, 'p3_sa_selected_*'),
    }
    records = []
    for batch in (16, 32, 64):
        for impl in ('CPU', 'Opt3', 'SA'):
            for run in (1, 2, 3):
                folder = (batch32[impl] / f'run_{run}' if batch == 32
                          else matrix / f'batch{batch}_{impl}_run{run}')
                path = folder / ('outputs/metrics.csv' if impl == 'CPU' else
                                  'metrics.csv' if batch == 32 else 'metrics/metrics.csv')
                if not path.is_file():
                    raise SystemExit('Missing metrics: ' + str(path))
                with path.open(newline='') as file:
                    epochs = list(csv.DictReader(file))
                if [int(r['epoch']) for r in epochs] != [1, 2, 3, 4, 5]:
                    raise SystemExit('Expected epochs 1–5: ' + str(path))
                for target in (0.90, 0.92, 0.93, 0.95):
                    train_s = train_eval_s = 0.0
                    reached = False
                    for row in epochs:
                        if impl == 'CPU':
                            step_train = float(row['train_wall_ms']) / 1000
                            step_eval = float(row['eval_wall_ms']) / 1000
                        else:
                            step_train = float(row['train_gpu_ms']) / 1000
                            step_eval = float(row['eval_wall_s'])
                        train_s += step_train
                        train_eval_s += step_train + step_eval
                        if float(row['val_accuracy']) + 1e-12 >= target:
                            reached = True
                            break
                    records.append({'batch': batch, 'implementation': impl, 'run': run,
                        'target_percent': target * 100, 'status': 'REACHED' if reached else 'NOT_REACHED',
                        'first_epoch': int(row['epoch']) if reached else '',
                        'cumulative_train_s': train_s if reached else '',
                        'cumulative_train_eval_s': train_eval_s if reached else '',
                        'observed_train_eval_s': train_eval_s,
                        'source_metrics': str(path)})

    dest = output / ('p3_accuracy_targets_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    dest.mkdir()
    with (dest / 'per_run.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = []
    for batch in (16, 32, 64):
        for impl in ('CPU', 'Opt3', 'SA'):
            for target in (90, 92, 93, 95):
                group = [r for r in records if r['batch'] == batch
                         and r['implementation'] == impl and r['target_percent'] == target]
                reached = [r for r in group if r['status'] == 'REACHED']
                all_reached = len(reached) == 3
                row = {'batch': batch, 'implementation': impl, 'target_percent': target,
                       'runs_reached': len(reached), 'runs_total': 3,
                       'mean_first_epoch': statistics.mean(r['first_epoch'] for r in reached) if all_reached else '',
                       'mean_train_s': statistics.mean(r['cumulative_train_s'] for r in reached) if all_reached else '',
                       'mean_train_eval_s': statistics.mean(r['cumulative_train_eval_s'] for r in reached) if all_reached else ''}
                summary.append(row)
                if all_reached:
                    print(f"ACC B={batch} {impl} target={target}%: "
                          f"epoch={row['mean_first_epoch']:.2f} "
                          f"train+eval={row['mean_train_eval_s']:.3f}s", flush=True)
                else:
                    print(f'ACC B={batch} {impl} target={target}%: reached {len(reached)}/3 within 5 epochs', flush=True)
    with (dest / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print('Upload this file:', dest / 'summary.csv')


if __name__ == '__main__':
    main()
