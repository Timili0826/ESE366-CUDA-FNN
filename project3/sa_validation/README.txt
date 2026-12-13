From project3 run:
    bash sa_validation/run_selected.sh

Creates a separate executable and timestamped output folder.
Original source and baseline executable are preserved.

GPU training tasks: Forward L1, dW1, SGD W1.
CPU tasks: Gather, later forward layers, loss, metrics, remaining backward
and parameter updates. Copies use the measured pageable-buffer approach.
Each batch uploads X and b1, reads z1 and a1, and uploads delta1.
Evaluation remains GPU-only after uploading updated CPU parameters.
That evaluation synchronization is outside the training event interval.
Original configuration messages describe inherited Opt3 kernel settings.
The opening SA TRAINING message describes the actual training placement.

Checks compare outputs, gradients and updated parameters against Opt3
over two successive batches at batch sizes 1, 7 and 32.
Training proceeds only if all checks pass.
Final timing comparison uses epochs 2-5 of three runs, matching A1.
The train_gpu_ms field is an event interval that includes CPU-induced
GPU idle time. It is not a sum of GPU kernels.

This package has been generated and statically checked in a workspace
without CUDA. Compilation and actual correctness checks require Jetson.
