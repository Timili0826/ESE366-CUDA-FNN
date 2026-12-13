"""Create an isolated SA-selected implementation from the local Opt3 source."""
import sys
from pathlib import Path

source = (Path(__file__).resolve().parents[2] / 'project2/cuda_03_register_reuse/fnn_cuda_opt3.cu').read_text()
extra = Path(__file__).with_name('hybrid.inc').read_text()
marker = 'static int train(int argc, char** argv, const cudaDeviceProp& prop) {'
if source.count(marker) != 1:
    sys.exit('Unexpected Opt3 train entry')
prefix, train_and_main = source.split(marker)
train, main = train_and_main.split('int main(int argc, char** argv) {', 1)


def replace_once(text, old, new):
    if text.count(old) != 1:
        sys.exit('Unexpected source anchor: ' + old[:100])
    return text.replace(old, new, 1)


train = replace_once(train,
    'GpuNetwork gpu(reference.n, batch, threads, tile, policy, fusion, dw1_rows);',
    'SelectedNetwork gpu(reference.n, batch, threads, tile, policy, fusion, dw1_rows);')
train = replace_once(train,
    'gather(gpu, train_data, indices.p, 0, std::min(batch, ntrain));',
    'gpu.gather_cpu(host.train, host.indices, 0, std::min(batch, ntrain));')
train = replace_once(train,
    'gather(gpu, train_data, indices.p, offset, actual);',
    'gpu.gather_cpu(host.train, host.indices, offset, actual);')
train = replace_once(train,
    'Metrics online = get_metrics(gpu, ntrain);',
    'Metrics online = gpu.online_metrics(ntrain);')
train = replace_once(train,
    'auto eval_start = Clock::now();',
    'auto eval_start = Clock::now();\n        gpu.sync_evaluation_parameters();')
train = train.replace('implementation=CUDA opt3 dW1 register reuse FP32',
                      'implementation=SA selected GPU N02 N15 N17 FP32')
# Keep original GPU-only evaluation and sample export behavior.
export = train.index('std::ofstream predictions(')
tail = train[export:]
tail = tail.replace('gather(gpu, test_data, nullptr, offset, actual);',
                    'gather(static_cast<GpuNetwork&>(gpu), test_data, nullptr, offset, actual);')
tail = tail.replace('gpu.forward(actual);', 'static_cast<GpuNetwork&>(gpu).forward(actual);')
tail = tail.replace('gpu.loss(actual);', 'static_cast<GpuNetwork&>(gpu).loss(actual);')
train = train[:export] + tail
check = '        if (argc == 2 && std::string(argv[1]) == "--check") {'
main = replace_once(main, check,
    '        if (argc == 2 && std::string(argv[1]) == "--check-selected")\n'
    '            return check_selected() ? 0 : 2;\n' + check)
main = '    std::cout << "SA TRAINING: GPU N02,N15,N17; other nodes CPU. Evaluation GPU-only.\\n";\n' + main
Path(sys.argv[1]).write_text(prefix + extra + '\n' + marker + train +
                             'int main(int argc, char** argv) {\n' + main)
