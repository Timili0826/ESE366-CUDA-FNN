# Project 3 · CPU/GPU 节点分配实验

原始工程在压缩包的 `project2/ESE_366_PSoC_Labs/FNN/`。顶层 `project3/a.cu` 仅包含一行 hello，已按要求排除。

| 归档内容 | 当前用途或位置 |
|---|---|
| FNN/main.c | cpu_reference/main.c，保留原实验的计时插入点，链接 ../project2/cpu 的头文件和实现 |
| FNN/cuda_opt3/sa_validation | sa_validation，读取 ../project2/cuda_03_register_reuse/fnn_cuda_opt3.cu 生成 hybrid |
| FNN/cuda_opt3/run_cpu_profile.sh | run_cpu_profile.sh，测量各节点的 CPU 开销 |
| FNN 根目录实验脚本 | 本目录的 CPU 对照、资源 profiling、batch 和 threads 扫描、阈值分析入口 |
| FNN/outputs/p3_* | outputs/ 下保留原始目录名、日志、指标、生成源码及 profiler 数据 |
| 顶层 profiling | profiling/ 下的独立 CUDA 设备、内存访问及向量加法测量 |
| 各旧工作副本的 Project 2 结果 | ../project2/archive/ 按来源保存 |

归档提供了 CPU 节点测量、GPU trace、对照组和 SA 选定的映射。hybrid 在 GPU 上计算 N02、N15、N17，其余训练节点在 CPU 上计算，评估沿用 Opt3。归档中未找到独立的 cost function 或 simulated annealing 搜索程序；重跑搜索需要补充原始实现及参数。

## 运行

从本目录执行。CPU reference 和 hybrid 的正式训练均使用原脚本中的 5 epochs、学习率 0.01、batch 32、3 次重复。项目运行需要共享的 ../data/mnist。CUDA 默认面向 sm_87。

```sh
# CPU，保留原实验计时方式
bash run_cpu_reference.sh

# Jetson，生成并校验选定的 hybrid，再训练
bash sa_validation/run_selected.sh

# 在两种正式训练完成后扫描 batch、线程数
python3 run_matrix_sizes.py
python3 run_architecture.py

# 节点与设备性能测量（资源采集需要 Nsight Compute 权限）
bash run_cpu_profile.sh
bash run_resource_profile.sh

# 读取历史或新生成的结果，每次创建新的时间戳目录
python3 analyze_accuracy_targets.py
```

CPU、hybrid 和节点 profiling 的 shell 入口支持 `--build-only`，编译产物输出到临时目录。归档中的 Jetson 可执行文件仅作实验记录；运行扫描前应先在目标设备重新构建并完成正式训练。归档日志和校验文件中的旧路径保留原样。
