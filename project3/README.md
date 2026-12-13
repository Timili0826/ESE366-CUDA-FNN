# Project 3 · Hardware–software codesign of an optimized CUDA FNN

The experiment uses measured CPU node costs and GPU traces to partition the Project 2 training graph. The selected hybrid places N02 (first-layer forward pass), N15 (first-layer weight gradient) and N17 (first-layer weight update) on the GPU. The report describes the cost model, simulated annealing, control experiments and limitations. The archived source includes the selected mapping and its validation harness. A standalone search implementation was absent from the supplied archive. [Read the report](ESE366_Project_3.pdf)

## Reproduce the experiments

Run these commands from the project3 directory. Training uses the shared dataset in ../data/mnist. The original CPU and hybrid comparisons use three five-epoch runs with batch size 32 and learning rate 0.01.

| Command | Purpose |
|---|---|
| `python3 analyze_accuracy_targets.py` | Recompute time to validation-accuracy thresholds from archived metrics |
| `bash run_cpu_reference.sh` | Build the timed CPU driver against the Project 2 C implementation and run the CPU comparison |
| `bash sa_validation/run_selected.sh` | Generate the hybrid from Project 2 Opt3, check numerical agreement and train on Jetson |
| `python3 run_matrix_sizes.py` | Compare batch sizes after building and running the CPU and hybrid experiments |
| `python3 run_architecture.py` | Sweep GPU threads per block for Opt3 and the hybrid |
| `bash run_cpu_profile.sh` | Measure per-node CPU costs |
| `bash run_resource_profile.sh` | Collect GPU resource measurements using Nsight Compute on Jetson |

The CPU reference, hybrid and CPU node profiling shell scripts accept `--build-only`. This writes build products to a temporary directory. CUDA builds default to sm_87.

## Files and results

- `cpu_reference/` preserves the original timing driver's source. It uses headers and implementations from `../project2/cpu/`.
- `sa_validation/` generates and validates the hybrid using `../project2/cuda_03_register_reuse/`.
- `outputs/` preserves the original experiment directories, generated source, metrics, traces and logs. Rebuild the executables on the target device before running new sweeps.
- `profiling/` contains standalone device, memory-access and vector-add measurements. Historical logs and checksums retain their original paths.
