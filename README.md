# ESE 366 · MNIST training on CPU and CUDA

Project 2 trains a 784 → 128 → 64 → 10 feedforward network to classify handwritten digits. Starting from a serial C reference, it builds a CUDA baseline and measures three optimizations on Jetson Orin. The final version, Opt3, combines selective tiling, forward fusion and register reuse. [Project 2 implementation and report](project2/README.md)

## Project 3 · Hardware–software codesign

Project 3 uses Opt3 to study where each training operation should run. CPU measurements and GPU traces supply weights for a graph-level cost model. Simulated annealing selects a hybrid mapping that runs the first layer’s forward pass, weight gradient and weight update on the GPU. The remaining training tasks run on the CPU. Evaluation uses the GPU.

At batch size 32, Opt3 took **443.398 ms** per training epoch and the hybrid took **1,681.243 ms**, averaged over epochs 2–5 of three Jetson runs. Their epoch-five validation accuracies were 93.4083% and 93.4250%, respectively. For this workload, keeping training on the GPU gave the shorter measured runtime. [Project 3 report](project3/ESE366_Project_3.pdf) · [Experiments and archived measurements](project3/README.md)

## Run from the repository root

Test the Project 2 CPU implementation with a small fixture:

```sh
make -C project2/cpu
python3 project2/tests/test_cpu_output.py project2/cpu/fnn
```

Reproduce the Project 3 accuracy-threshold analysis from archived metrics:

```sh
python3 project3/analyze_accuracy_targets.py
```

Both projects use the shared MNIST dataset in `data/mnist/`. On a compatible Jetson, run `bash project3/sa_validation/run_selected.sh` to build, check and train the hybrid.
