#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project_root=$PWD
opt3="$project_root/../project2/cuda_03_register_reuse"
make -C "$opt3"

package="$project_root/sa_validation"
out="$project_root/outputs/p3_sa_selected_$(date +%Y%m%d_%H%M%S)"
if [[ ${1:-} == --build-only ]]; then
    out=$(mktemp -d)
    echo "Build directory: $out"
else
    mkdir "$out"
fi
python3 "$package/build_selected.py" "$out/fnn_selected.cu"
nvcc -O3 -Xcompiler -O3 -std=c++17 -arch=sm_87 -I"$opt3" -I"$project_root/../project2/cpu/include" \
    "$out/fnn_selected.cu" "$opt3"/build/dataset.o "$opt3"/build/network.o "$opt3"/build/layer.o \
    "$opt3"/build/activation.o "$opt3"/build/loss.o -o "$out/fnn_selected"
if [[ ${1:-} == --build-only ]]; then exit 0; fi
"$out/fnn_selected" --check-selected > "$out/checks.log" 2>&1 || {
    cat "$out/checks.log"
    exit 1
}
tail -1 "$out/checks.log"
for run in 1 2 3; do
    "$out/fnn_selected" ../data/mnist 5 0.01 32 \
        "$out/run_$run" 128 16 targeted on 2 > "$out/run_$run.log" 2>&1 || {
        cat "$out/run_$run.log"
        exit 1
    }
done
python3 - "$out" <<'PY'
import csv
import statistics
import sys
from pathlib import Path

means=[]
for run in range(1,4):
    with (Path(sys.argv[1])/f'run_{run}'/'metrics.csv').open() as file:
        rows=list(csv.DictReader(file))
    if [int(r['epoch']) for r in rows] != [1,2,3,4,5]:
        sys.exit('Incomplete epoch output')
    mean=statistics.mean(float(r['train_gpu_ms']) for r in rows[1:])
    means.append(mean)
    print(f"SA run {run}: {mean:.3f} ms/epoch | epoch 5 val_acc={float(rows[-1]['val_accuracy']):.4%}")
mean=statistics.mean(means)
print(f'SA mean: {mean:.3f} ms/epoch')
print(f'SA - A1: {mean-443.398:+.3f} ms/epoch')
print('Saved validation results:',sys.argv[1])
PY
