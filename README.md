# ESE366 · CPU 与 CUDA 神经网络实验

[Project 2](project2/README.md) 从 MNIST 的 CPU FNN reference 出发，建立 CUDA baseline，然后通过 Opt1–Opt3 优化训练。Project 3 的实验在此基础上研究 cost function、simulated annealing 和 hybrid，并与同仓库的 CPU reference 和 Opt3 对照。

## Project 2

从仓库根目录运行：

```sh
cd project2
make -C cpu
python3 tests/test_cpu_output.py cpu/fnn
```

完整训练使用共享数据集 `data/mnist/`。在 `project2/` 下运行 `make -C cpu run`。CUDA 构建、训练和分析入口见 [Project 2 指南](project2/README.md)。

## Project 3

在仓库根目录运行以下命令，可根据归档的 CPU、Opt3 与 hybrid 测量值重新计算达到目标验证准确率所需的时间：
```sh
python3 project3/analyze_accuracy_targets.py
```

Jetson 训练入口为 `bash project3/sa_validation/run_selected.sh`。该脚本从 Project 2 的 Opt3 生成 hybrid 训练程序，先检查数值一致性，再运行实验。CPU 计时程序复用 Project 2 的 C 源码与头文件。两项目共用根目录的 MNIST。完整命令、归档映射和资料缺口见 [Project 3 指南](project3/README.md)。
