#!/usr/bin/env bash
# Run from FNN root, containing main.c, src/, include/, and data/mnist/.
set -euo pipefail
cd "$(dirname "$0")"
project_root=$(pwd)
out="$project_root/outputs/p3_cpu_reference_$(date +%Y%m%d_%H%M%S)"
if [[ ${1:-} == --build-only ]]; then
    out=$(mktemp -d)
    echo "Build directory: $out"
else
    mkdir "$out"
fi
python3 - "$out/main_timed.c" <<'PY'
from pathlib import Path
import sys

source = Path('cpu_reference/main.c').read_text()
def replace_once(old, new):
    global source
    if source.count(old) != 1:
        sys.exit('CPU timing patch: unexpected source anchor: ' + old[:100])
    source = source.replace(old, new, 1)

replace_once('int main(int argc, char **argv)', '''static double wall_seconds(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(1);
    }
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)''')
replace_once('clock_t start = clock();',
             'clock_t start = clock();\n        double train_start = wall_seconds();')
replace_once('// Evaluate training and validation performance.',
             'double train_wall_ms = (wall_seconds() - train_start) * 1000.0;\n'
             '        double eval_start = wall_seconds();\n'
             '        // Evaluate training and validation performance.')
replace_once('double elapsed = (double)(clock() - start) / CLOCKS_PER_SEC;',
             'double eval_wall_ms = (wall_seconds() - eval_start) * 1000.0;\n'
             '        double elapsed = (double)(clock() - start) / CLOCKS_PER_SEC;')
replace_once('epoch,train_loss,train_accuracy,val_loss,val_accuracy\\n',
             'epoch,train_loss,train_accuracy,val_loss,val_accuracy,train_wall_ms,eval_wall_ms\\n')
replace_once('"%d,%.6f,%.6f,%.6f,%.6f\\n"',
             '"%d,%.6f,%.6f,%.6f,%.6f,%.9f,%.9f\\n"')
replace_once('epoch, train_eval_loss, train_acc, val_loss, val_acc);',
             'epoch, train_eval_loss, train_acc, val_loss, val_acc,\n'
             '                train_wall_ms, eval_wall_ms);')
Path(sys.argv[1]).write_text(source)
PY

# Preserve the original Makefile's -O2 setting and serial C implementation.
gcc -O2 -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L \
    -I"$project_root/../project2/cpu/include" "$out/main_timed.c" "$project_root/../project2/cpu"/src/*.c \
    -o "$out/fnn_cpu_timed" -lm
gcc --version > "$out/compiler.txt"
sha256sum cpu_reference/main.c "$out/main_timed.c" ../project2/cpu/src/*.c > "$out/source_sha256.txt"
if [[ ${1:-} == --build-only ]]; then exit 0; fi
for run in 1 2 3; do
    mkdir -p "$out/run_$run/outputs"
    echo "CPU reference run $run/3..."
    (
        cd "$out/run_$run"
        "$out/fnn_cpu_timed" "$project_root/../data/mnist" 5 0.01 32 > run.log 2>&1
    ) || { cat "$out/run_$run/run.log"; exit 1; }
done
python3 - "$out" <<'PY'
import csv
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
means = []
for run in range(1, 4):
    with (root / f'run_{run}' / 'outputs' / 'metrics.csv').open() as file:
        rows = list(csv.DictReader(file))
    if [int(r['epoch']) for r in rows] != [1, 2, 3, 4, 5]:
        sys.exit('Incomplete CPU epoch data')
    mean = statistics.mean(float(r['train_wall_ms']) for r in rows[1:])
    means.append(mean)
    print(f"CPU run {run}: {mean:.3f} ms/epoch | epoch 5 val_acc={float(rows[-1]['val_accuracy']):.4%}")
mean = statistics.mean(means)
print(f'CPU mean: {mean:.3f} ms/epoch (3 runs, epochs 2–5)')
print(f'Opt3 speedup over CPU: {mean / 443.398:.3f}x')
print(f'SA hybrid speedup over CPU: {mean / 1681.243:.3f}x')
print('Saved CPU reference results:', root)
PY
