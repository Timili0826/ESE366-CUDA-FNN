#!/usr/bin/env bash
set -euo pipefail

# Run from the FNN project root using the existing Opt3 executable.
cd "$(dirname "$0")"
test -x ../project2/cuda_03_register_reuse/fnn_cuda_opt3
test -d ../data/mnist
ncu_path=$(command -v ncu)
resource_dir="$PWD/outputs/p3_resources_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$resource_dir"
printf 'Output directory: %s\n' "$resource_dir"
"$ncu_path" --version > "$resource_dir/ncu_version.txt"
sudo -v

profile_one() {
    local label="$1" kernel="$2" skip="$3"
    printf '\nCollecting %s\n' "$label"
    if ! sudo "$ncu_path" \
        --section LaunchStats --section Occupancy \
        --section SpeedOfLight --section MemoryWorkloadAnalysis \
        --section MemoryWorkloadAnalysis_Tables --section SchedulerStats \
        --kernel-name-base function --kernel-name "$kernel" \
        --launch-skip "$skip" --launch-count 1 \
        --cache-control all --clock-control none \
        --export "$resource_dir/$label" \
        ../project2/cuda_03_register_reuse/fnn_cuda_opt3 "$PWD/../data/mnist" 1 0.01 32 \
        "$resource_dir/${label}_training" 128 16 targeted on 2 \
        2>&1 | tee "$resource_dir/${label}_console.txt"; then
        printf 'Collection failed for %s. See its console log.\n' "$label" >&2
        return 1
    fi
    sudo "$ncu_path" --import "$resource_dir/$label.ncu-rep" \
        --page details > "$resource_dir/$label.txt"
    sudo "$ncu_path" --import "$resource_dir/$label.ncu-rep" \
        --page raw --csv > "$resource_dir/$label.csv"
}

# Warm-up invokes each backward role once and forward_fused three times.
# Each filter then selects the first matching launch in real training.
profile_one forward_l1 forward_fused 3
profile_one da1 matmul_tiled 1
profile_one dw1 dw1_register2 1

printf '\nCompleted. Send forward_l1.txt, da1.txt, and dw1.txt from:\n%s\n' "$resource_dir"
