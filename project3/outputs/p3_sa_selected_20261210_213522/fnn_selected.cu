// ESE 366: optimization 3, dW1 register reuse with two outputs per thread.
// CPU reference: Timili0826/ESE_366_PSoC_Labs/FNN, see README.md.
// Keep opt1's selective dA1 tiling and opt2's forward fusion, equations/FP32.
// Change only first-layer weight-gradient work/thread; no approximate math.
#include <cuda_runtime.h>

extern "C" {
#include "dataset.h"
#include "network.h"
#include "loss.h"
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <cerrno>

static void cuda_check(cudaError_t e, const char* expr, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA line ") + std::to_string(line) +
                                 " (" + expr + "): " + cudaGetErrorString(e));
}
#define CUDA(expr) cuda_check((expr), #expr, __LINE__)
#define LAUNCH_CHECK() CUDA(cudaGetLastError())

template<class T> struct Buffer {
    T* p = nullptr;
    size_t count = 0;
    Buffer() = default;
    explicit Buffer(size_t n) { allocate(n); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& b) noexcept : p(b.p), count(b.count) { b.p = nullptr; b.count = 0; }
    Buffer& operator=(Buffer&& b) noexcept {
        if (this != &b) {
            if (p) cudaFree(p);
            p = b.p; count = b.count; b.p = nullptr; b.count = 0;
        }
        return *this;
    }
    void allocate(size_t n) {
        if (p || !n || n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::runtime_error("Invalid buffer allocation");
        CUDA(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
        count = n;
    }
    ~Buffer() { if (p) cudaFree(p); }
    void upload(const T* x, size_t n) {
        if (n > count) throw std::runtime_error("Buffer upload overflow");
        CUDA(cudaMemcpy(p, x, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read(size_t n) const {
        if (n > count) throw std::runtime_error("Buffer read overflow");
        std::vector<T> out(n);
        CUDA(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct Event {
    cudaEvent_t e = nullptr;
    Event() { CUDA(cudaEventCreate(&e)); }
    ~Event() { if (e) cudaEventDestroy(e); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

// OPTIMIZATION: this row-major GEMM is the main candidate for shared-memory
// tiling. Adjacent threads compute adjacent output columns. Transpose flags
// change indexing; no separate global-memory transpose buffer is needed.
__global__ void matmul_naive(const float* a, const float* b, float* c,
                             int m, int n, int k, bool transpose_a, bool transpose_b) {
    size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= static_cast<size_t>(m) * n) return;
    int row = static_cast<int>(id / n), col = static_cast<int>(id % n);
    float sum = 0.0f;
    for (int t = 0; t < k; ++t) {
        float av = transpose_a ? a[static_cast<size_t>(t) * m + row]
                               : a[static_cast<size_t>(row) * k + t];
        float bv = transpose_b ? b[static_cast<size_t>(col) * k + t]
                               : b[static_cast<size_t>(t) * n + col];
        sum += av * bv;
    }
    c[id] = sum;
}

// OPT3: dW1 = X^T * delta. Physical inputs are X[batch,inputs] and
// delta[batch,outputs]; output is dW[inputs,outputs], matching GPU W layout.
// Each thread owns TWO adjacent input-feature rows at the same output column.
// Neighboring lanes still access neighboring delta/output columns.
// Reuse one delta load for two accumulators: three source-level input loads
// for two outputs instead of four. Actual cache/DRAM savings must be measured.
// This also shares loop/index work and exposes independent accumulator chains.
// No shared memory, atomics, block barrier, or K-loop unrolling is added.
__global__ void dw1_register2(const float* x, const float* delta, float* dw,
                              int inputs, int outputs, int batch) {
    size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t pairs = (static_cast<size_t>(inputs) + 1) / 2;
    if (id >= pairs * outputs) return;
    const int row0 = 2 * static_cast<int>(id / outputs);
    const int col = static_cast<int>(id % outputs);
    float sum0 = 0.0f;
    // Place the odd-row guard outside the reduction loop. The fixed first
    // layer has 784 rows, so every valid thread takes the paired path.
    if (row0 + 1 < inputs) {
        float sum1 = 0.0f;
        for (int b = 0; b < batch; ++b) {
            const float d = delta[static_cast<size_t>(b) * outputs + col];
            const size_t base = static_cast<size_t>(b) * inputs + row0;
            const float x0 = x[base], x1 = x[base + 1];
            sum0 += x0 * d;
            sum1 += x1 * d;
        }
        dw[static_cast<size_t>(row0) * outputs + col] = sum0;
        dw[static_cast<size_t>(row0 + 1) * outputs + col] = sum1;
    } else {
        // General correctness for an odd input width: one final row only.
        for (int b = 0; b < batch; ++b)
            sum0 += x[static_cast<size_t>(b) * inputs + row0] *
                    delta[static_cast<size_t>(b) * outputs + col];
        dw[static_cast<size_t>(row0) * outputs + col] = sum0;
    }
}

// OPT2: forward-only (non-transposed) GEMM with a fused bias/activation epilogue.
// Keep the scalar dot-product algorithm and one output/thread. Add bias AFTER
// the dot product, matching opt1's ordering rather than initializing sum=bias.
// The accumulator goes directly to the epilogue, avoiding a raw GEMM-result
// store/reload and one kernel boundary per layer. This does not imply a
// proportional reduction in DRAM traffic: the unfused result may hit cache.
__global__ void forward_fused(const float* a, const float* w, const float* bias,
                              float* z, float* output, int m, int n, int k, bool relu) {
    size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= static_cast<size_t>(m) * n) return;
    int row = static_cast<int>(id / n), col = static_cast<int>(id % n);
    float sum = 0.0f;
    for (int t = 0; t < k; ++t) {
        float av = a[static_cast<size_t>(row) * k + t];
        float bv = w[static_cast<size_t>(t) * n + col];
        sum += av * bv;
    }
    float value = sum + bias[col];
    z[id] = value; // Preserve preactivation for the backward ReLU mask/checks.
    output[id] = relu ? fmaxf(value, 0.0f) : value; // Last layer stays linear.
}

// OPT1: TILE is independent of the 1-D threads setting used by other kernels.
// Transposed operands are loaded along their PHYSICAL contiguous dimension,
// then placed transposed in shared memory. No global transpose buffer is used.
// Padding limits bank conflicts during these transposed shared-memory stores;
// it is not a claim of conflict-free access for every warp/tile arrangement.
template<int TILE>
__global__ void matmul_tiled(const float* a, const float* b, float* c,
                             int m, int n, int k, bool transpose_a, bool transpose_b) {
    __shared__ float tile_a[TILE][TILE + 1];
    __shared__ float tile_b[TILE][TILE + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row_base = blockIdx.y * TILE;
    const int col_base = blockIdx.x * TILE;
    const int row = row_base + ty, col = col_base + tx;
    float sum = 0.0f;
    for (int k0 = 0; k0 < k; k0 += TILE) {
        // BEGIN COOPERATIVE LOADS (also used by the local phased index check).
        if (!transpose_a) {
            tile_a[ty][tx] = (row < m && k0 + tx < k)
                ? a[static_cast<size_t>(row) * k + k0 + tx] : 0.0f;
        } else {
            tile_a[tx][ty] = (k0 + ty < k && row_base + tx < m)
                ? a[static_cast<size_t>(k0 + ty) * m + row_base + tx] : 0.0f;
        }
        if (!transpose_b) {
            tile_b[ty][tx] = (k0 + ty < k && col < n)
                ? b[static_cast<size_t>(k0 + ty) * n + col] : 0.0f;
        } else {
            tile_b[tx][ty] = (col_base + ty < n && k0 + tx < k)
                ? b[static_cast<size_t>(col_base + ty) * k + k0 + tx] : 0.0f;
        }
        // END COOPERATIVE LOADS
        // No early return: even out-of-range output threads supply tile data
        // and MUST participate in both block-wide barriers in every phase.
        __syncthreads();
        // Keep this loop rolled to isolate tiling from explicit unrolling.
        #pragma unroll 1
        for (int p = 0; p < TILE; ++p)
            sum += tile_a[ty][p] * tile_b[p][tx];
        __syncthreads(); // All readers finish before the next tile overwrites it.
    }
    if (row < m && col < n) c[static_cast<size_t>(row) * n + col] = sum;
}

enum class GemmPolicy { Targeted, All, Naive };

static const char* policy_name(GemmPolicy policy) {
    return policy == GemmPolicy::Targeted ? "targeted" :
           policy == GemmPolicy::All ? "all" : "naive";
}

// Measurements of opt1 showed dA1 benefits, but forward L1 and dW1 regress.
// For the fixed network, the transposed-B condition selects only dA1.
// This is a measured-workload rule, not a universal GEMM heuristic.
static bool use_tiled(int m, int n, int k, bool transpose_b, int tile, GemmPolicy policy) {
    return policy == GemmPolicy::All ||
           (policy == GemmPolicy::Targeted && transpose_b &&
            m >= tile && n >= 128 && k >= tile);
}

template<int TILE>
static void launch_tiled(const float* a, const float* b, float* c,
                          int m, int n, int k, bool ta, bool tb) {
    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
    matmul_tiled<TILE><<<grid, block>>>(a, b, c, m, n, k, ta, tb);
}

// Unfused control retained to compare opt1 versus opt2 in the same executable.
__global__ void bias_activation(float* z, float* out, const float* bias,
                                int batch, int width, bool relu) {
    size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= static_cast<size_t>(batch) * width) return;
    float v = z[id] + bias[id % width];
    z[id] = v;
    out[id] = relu ? fmaxf(v, 0.0f) : v;
}

__global__ void activation_backward(const float* z, float* gradient, int count) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < count && z[id] <= 0.0f) gradient[id] = 0.0f;
}

// OPTIMIZATION: one thread per sample is intentionally simple. For many
// classes, investigate parallel max/sum reductions. Standard expf/logf are
// used here; approximate math needs a separate accuracy experiment.
__global__ void loss_gradient(const float* logits, const unsigned char* labels,
                              float* delta, float* losses, int* predictions,
                              int batch, int classes) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) return;
    const float* z = logits + static_cast<size_t>(row) * classes;
    float maxv = z[0];
    int predicted = 0;
    for (int j = 1; j < classes; ++j) {
        if (z[j] > maxv) { maxv = z[j]; predicted = j; }
    }
    float sum = 0.0f;
    for (int j = 0; j < classes; ++j) sum += expf(z[j] - maxv);
    losses[row] = maxv + logf(sum) - z[labels[row]];
    predictions[row] = predicted;
    for (int j = 0; j < classes; ++j)
        delta[static_cast<size_t>(row) * classes + j] =
            expf(z[j] - maxv) / sum - (j == labels[row] ? 1.0f : 0.0f);
}

// Each parameter-gradient output is overwritten for this batch. We do not
// need atomics or a separate zero-gradient pass for the GEMM outputs.
__global__ void bias_gradient(const float* delta, float* db, int batch, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float sum = 0.0f;
    for (int row = 0; row < batch; ++row) sum += delta[row * width + col];
    db[col] = sum;
}

// OPTIMIZATION: investigate elements/thread and unrolling only after timing.
// Dividing by the actual batch size handles a partial final batch correctly.
__global__ void sgd_update(float* parameter, const float* gradient,
                           size_t count, float learning_rate, float inv_batch) {
    size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < count) parameter[id] -= learning_rate * inv_batch * gradient[id];
}

// Keep all dataset pixels resident. Only shuffled indices are uploaded each
// epoch. Neighboring threads gather neighboring pixels of the same sample.
__global__ void gather_batch(const float* images, const unsigned char* labels,
                             const int* indices, int offset, int batch, int width,
                             float* out, unsigned char* out_labels) {
    size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= static_cast<size_t>(batch) * width) return;
    int row = static_cast<int>(id / width), col = static_cast<int>(id % width);
    int sample = indices ? indices[offset + row] : offset + row;
    out[id] = images[static_cast<size_t>(sample) * width + col];
    if (col == 0) out_labels[row] = labels[sample];
}

// Monitoring reduction only; no per-batch D2H transfer. A single thread sums
// this small batch in a deterministic order, with double accumulation.
// OPTIMIZATION: consider a parallel reduction if this becomes a bottleneck.
__global__ void accumulate_metrics(const float* losses, const int* predictions,
                                   const unsigned char* labels, double* totals, int batch) {
    if (blockIdx.x || threadIdx.x) return;
    double loss = 0.0, correct = 0.0;
    for (int i = 0; i < batch; ++i) {
        loss += losses[i];
        correct += predictions[i] == labels[i];
    }
    totals[0] += loss;
    totals[1] += correct;
}

static int grid_size(size_t n, int threads) {
    size_t blocks = (n + threads - 1) / threads;
    if (!blocks || blocks > 2147483647u) throw std::runtime_error("Invalid grid size");
    return static_cast<int>(blocks);
}

struct CpuNetwork {
    Network n{};
    CpuNetwork(const std::vector<int>& widths, unsigned seed) {
        std::vector<ActivationType> acts(widths.size() - 1, RELU);
        acts.back() = LINEAR;
        std::srand(seed);
        if (network_init(&n, widths.data(), acts.data(), static_cast<int>(widths.size())))
            throw std::runtime_error("CPU reference initialization failed");
    }
    ~CpuNetwork() { network_free(&n); }
    CpuNetwork(const CpuNetwork&) = delete;
    CpuNetwork& operator=(const CpuNetwork&) = delete;
};

struct GpuLayer {
    int in, out;
    // CPU stores W[out,in]. GPU stores its transpose W[in,out] so that
    // forward GEMM can read adjacent output columns with adjacent threads.
    Buffer<float> w, b, z, output, delta, dw, db;
    GpuLayer(int input, int outputs, int capacity)
        : in(input), out(outputs), w(static_cast<size_t>(input) * outputs), b(outputs),
          z(static_cast<size_t>(capacity) * outputs),
          output(static_cast<size_t>(capacity) * outputs),
          delta(static_cast<size_t>(capacity) * outputs),
          dw(static_cast<size_t>(input) * outputs), db(outputs) {}
};

struct GpuNetwork {
    std::vector<GpuLayer> layers;
    int capacity, threads, tile, input_width, classes, dw1_rows;
    GemmPolicy policy;
    bool fuse_forward;
    Buffer<float> input, losses;
    Buffer<unsigned char> labels;
    Buffer<int> predictions;
    Buffer<double> totals;

    GpuNetwork(const Network& reference, int batch_capacity, int block_threads,
               int tile_edge = 16, GemmPolicy gemm_policy = GemmPolicy::Targeted,
               bool forward_fusion = true, int dw1_outputs = 2)
        : capacity(batch_capacity), threads(block_threads), tile(tile_edge),
          input_width(reference.layers[0].input_size),
          classes(reference.layers[reference.num_layers - 1].output_size), dw1_rows(dw1_outputs),
          policy(gemm_policy),
          fuse_forward(forward_fusion),
          input(static_cast<size_t>(capacity) * input_width), losses(capacity),
          labels(capacity), predictions(capacity), totals(2) {
        layers.reserve(reference.num_layers);
        for (int l = 0; l < reference.num_layers; ++l) {
            const Layer& cpu = reference.layers[l];
            layers.emplace_back(cpu.input_size, cpu.output_size, capacity);
            auto& g = layers.back();
            std::vector<float> transposed(g.w.count);
            for (int i = 0; i < g.in; ++i)
                for (int j = 0; j < g.out; ++j)
                    transposed[static_cast<size_t>(i) * g.out + j] =
                        cpu.weights[static_cast<size_t>(j) * g.in + i];
            g.w.upload(transposed.data(), transposed.size());
            g.b.upload(cpu.biases, g.out);
        }
    }

    void gemm(const float* a, const float* b, float* c,
              int m, int n, int k, bool ta = false, bool tb = false) {
        if (use_tiled(m, n, k, tb, tile, policy)) {
            if (tile == 8) launch_tiled<8>(a, b, c, m, n, k, ta, tb);
            else launch_tiled<16>(a, b, c, m, n, k, ta, tb);
        } else {
            matmul_naive<<<grid_size(static_cast<size_t>(m) * n, threads), threads>>>
                (a, b, c, m, n, k, ta, tb);
        }
        LAUNCH_CHECK();
    }
    void forward(int batch) {
        if (batch < 1 || batch > capacity) throw std::runtime_error("Invalid batch");
        const float* a = input.p;
        for (size_t l = 0; l < layers.size(); ++l) {
            auto& g = layers[l];
            if (fuse_forward) {
                forward_fused<<<grid_size(static_cast<size_t>(batch) * g.out, threads), threads>>>
                    (a, g.w.p, g.b.p, g.z.p, g.output.p, batch, g.out, g.in,
                     l + 1 < layers.size());
                LAUNCH_CHECK();
            } else {
                gemm(a, g.w.p, g.z.p, batch, g.out, g.in);
                bias_activation<<<grid_size(static_cast<size_t>(batch) * g.out, threads), threads>>>
                    (g.z.p, g.output.p, g.b.p, batch, g.out, l + 1 < layers.size());
                LAUNCH_CHECK();
            }
            a = g.output.p;
        }
    }
    void loss(int batch) {
        auto& last = layers.back();
        loss_gradient<<<grid_size(batch, threads), threads>>>
            (last.output.p, labels.p, last.delta.p, losses.p, predictions.p, batch, classes);
        LAUNCH_CHECK();
    }
    void backward(int batch) {
        // All layers use OLD weights. Only after the entire backward pass
        // completes are parameters updated, preserving backprop dependencies.
        for (int l = static_cast<int>(layers.size()) - 1; l >= 0; --l) {
            auto& g = layers[l];
            const float* a = l == 0 ? input.p : layers[l - 1].output.p;
            // dW = A^T * delta. Gradients are sums, not means, until update().
            if (l == 0 && dw1_rows == 2) {
                // Explicit first-layer selection; all other GEMMs keep opt2's
                // dispatch. Partial batches change K, not the dW output shape.
                size_t work = ((static_cast<size_t>(g.in) + 1) / 2) * g.out;
                dw1_register2<<<grid_size(work, threads), threads>>>
                    (a, g.delta.p, g.dw.p, g.in, g.out, batch);
                LAUNCH_CHECK();
            } else {
                gemm(a, g.delta.p, g.dw.p, g.in, g.out, batch, true, false);
            }
            bias_gradient<<<grid_size(g.out, threads), threads>>>
                (g.delta.p, g.db.p, batch, g.out);
            LAUNCH_CHECK();
            if (l > 0) {
                auto& prev = layers[l - 1];
                // dA_previous = delta * W^T, then ReLU's derivative.
                gemm(g.delta.p, g.w.p, prev.delta.p, batch, g.in, g.out, false, true);
                int count = batch * g.in;
                activation_backward<<<grid_size(count, threads), threads>>>
                    (prev.z.p, prev.delta.p, count);
                LAUNCH_CHECK();
            }
        }
    }
    void update(int batch, float lr) {
        for (auto& g : layers) {
            sgd_update<<<grid_size(g.w.count, threads), threads>>>
                (g.w.p, g.dw.p, g.w.count, lr, 1.0f / batch);
            LAUNCH_CHECK();
            sgd_update<<<grid_size(g.out, threads), threads>>>
                (g.b.p, g.db.p, g.out, lr, 1.0f / batch);
            LAUNCH_CHECK();
        }
    }
    void reset_metrics() { CUDA(cudaMemset(totals.p, 0, 2 * sizeof(double))); }
    void add_metrics(int batch) {
        accumulate_metrics<<<1, 1>>>(losses.p, predictions.p, labels.p, totals.p, batch);
        LAUNCH_CHECK();
    }
};

struct DeviceDataset {
    Buffer<float> images;
    Buffer<unsigned char> labels;
    explicit DeviceDataset(const Dataset& d)
        : images(static_cast<size_t>(d.count) * d.rows * d.cols), labels(d.count) {
        images.upload(d.images, images.count);
        labels.upload(d.labels, labels.count);
    }
};

static void gather(GpuNetwork& net, const DeviceDataset& d, const int* indices,
                   int offset, int batch) {
    gather_batch<<<grid_size(static_cast<size_t>(batch) * net.input_width, net.threads), net.threads>>>
        (d.images.p, d.labels.p, indices, offset, batch, net.input_width, net.input.p, net.labels.p);
    LAUNCH_CHECK();
}

struct Metrics { double loss, accuracy; };
static Metrics get_metrics(GpuNetwork& net, int count) {
    auto t = net.totals.read(2);
    if (!std::isfinite(t[0])) throw std::runtime_error("Nonfinite loss detected");
    return {t[0] / count, t[1] / count};
}
static Metrics evaluate(GpuNetwork& net, const DeviceDataset& d, const int* indices,
                        int offset, int count) {
    net.reset_metrics();
    for (int pos = 0; pos < count; pos += net.capacity) {
        int batch = std::min(net.capacity, count - pos);
        gather(net, d, indices, offset + pos, batch);
        net.forward(batch);
        net.loss(batch);
        net.add_metrics(batch);
    }
    return get_metrics(net, count);
}

// Uses mixed absolute/relative tolerance per value, not bitwise equality:
// CUDA FMA and summation order can differ from the C reference.
static bool compare(const std::string& name, const std::vector<float>& expected,
                     const std::vector<float>& actual, float atol = 3e-5f,
                     float rtol = 5e-4f) {
    if (expected.size() != actual.size()) throw std::runtime_error("Comparison shape mismatch");
    size_t bad = 0;
    double max_abs = 0.0, worst_scaled = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        double err = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        double tol = atol + rtol * std::fabs(expected[i]);
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || err > tol) ++bad;
        max_abs = std::max(max_abs, err);
        worst_scaled = std::max(worst_scaled, err / tol);
    }
    std::cout << "  " << name << ": " << (bad ? "FAIL" : "PASS")
              << " max_abs=" << max_abs << " max_error/tolerance=" << worst_scaled
              << " mismatches=" << bad << '/' << expected.size() << '\n';
    return bad == 0;
}

static std::vector<float> cpu_weight_layout(const GpuLayer& g, const Buffer<float>& buffer) {
    auto transposed = buffer.read(buffer.count);
    std::vector<float> out(buffer.count);
    for (int j = 0; j < g.out; ++j)
        for (int i = 0; i < g.in; ++i)
            out[static_cast<size_t>(j) * g.in + i] = transposed[static_cast<size_t>(i) * g.out + j];
    return out;
}

static bool check_case(const std::vector<int>& widths, int capacity, int batch, int threads,
                        int tile, GemmPolicy policy, bool fusion, int dw1_rows) {
    CpuNetwork cpu(widths, 39u);
    GpuNetwork gpu(cpu.n, capacity, threads, tile, policy, fusion, dw1_rows);
    std::vector<float> x(static_cast<size_t>(batch) * widths.front());
    std::vector<unsigned char> y(batch);
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i * 17u + 13u) % 101u) / 100.0f;
    for (int i = 0; i < batch; ++i) y[i] = static_cast<unsigned char>((i * 7 + 1) % widths.back());
    gpu.input.upload(x.data(), x.size());
    gpu.labels.upload(y.data(), y.size());
    std::cout << "Check widths=";
    for (int w : widths) std::cout << w << ' ';
    std::cout << "capacity=" << capacity << " actual_batch=" << batch
              << " tile=" << tile << " policy=" << policy_name(policy)
              << " forward_fusion=" << (fusion ? "on" : "off")
              << " dW1_rows/thread=" << dw1_rows << '\n';
    gpu.forward(batch);
    gpu.loss(batch);
    gpu.backward(batch);
    CUDA(cudaDeviceSynchronize());

    std::vector<std::vector<float>> expected_z(cpu.n.num_layers), expected_a(cpu.n.num_layers);
    for (int l = 0; l < cpu.n.num_layers; ++l) {
        expected_z[l].resize(static_cast<size_t>(batch) * widths[l + 1]);
        expected_a[l].resize(expected_z[l].size());
    }
    std::vector<float> loss(batch), delta(static_cast<size_t>(batch) * widths.back());
    network_zero_grad(&cpu.n);
    for (int row = 0; row < batch; ++row) {
        loss[row] = network_accumulate(&cpu.n, x.data() + static_cast<size_t>(row) * widths.front(), y[row]);
        for (int l = 0; l < cpu.n.num_layers; ++l) {
            const Layer& c = cpu.n.layers[l];
            std::copy(c.z, c.z + c.output_size, expected_z[l].begin() + static_cast<size_t>(row) * c.output_size);
            std::copy(c.outputs, c.outputs + c.output_size, expected_a[l].begin() + static_cast<size_t>(row) * c.output_size);
        }
        cross_entropy_logits(cpu.n.layers[cpu.n.num_layers - 1].outputs, widths.back(), y[row],
                             delta.data() + static_cast<size_t>(row) * widths.back());
    }
    bool ok = compare("sample losses", loss, gpu.losses.read(batch));
    ok &= compare("dLoss/dLogits", delta, gpu.layers.back().delta.read(delta.size()));
    for (int l = 0; l < cpu.n.num_layers; ++l) {
        Layer& c = cpu.n.layers[l];
        auto& g = gpu.layers[l];
        std::string tag = "layer " + std::to_string(l);
        ok &= compare(tag + " preactivation", expected_z[l], g.z.read(expected_z[l].size()));
        ok &= compare(tag + " output", expected_a[l], g.output.read(expected_a[l].size()));
        ok &= compare(tag + " dW", std::vector<float>(c.grad_weights, c.grad_weights + g.w.count), cpu_weight_layout(g, g.dw));
        ok &= compare(tag + " db", std::vector<float>(c.grad_biases, c.grad_biases + c.output_size), g.db.read(g.out));
    }
    network_step(&cpu.n, 0.01f, batch);
    gpu.update(batch, 0.01f);
    for (int l = 0; l < cpu.n.num_layers; ++l) {
        Layer& c = cpu.n.layers[l];
        auto& g = gpu.layers[l];
        std::string tag = "layer " + std::to_string(l);
        ok &= compare(tag + " updated W", std::vector<float>(c.weights, c.weights + g.w.count), cpu_weight_layout(g, g.w));
        ok &= compare(tag + " updated b", std::vector<float>(c.biases, c.biases + c.output_size), g.b.read(g.out));
    }
    // A second pass checks that the updated network is also evaluated correctly.
    gpu.forward(batch);
    std::vector<float> expected(static_cast<size_t>(batch) * widths.back());
    for (int row = 0; row < batch; ++row) {
        const float* p = network_forward(&cpu.n, x.data() + static_cast<size_t>(row) * widths.front());
        std::copy(p, p + widths.back(), expected.begin() + static_cast<size_t>(row) * widths.back());
    }
    ok &= compare("post-update logits", expected, gpu.layers.back().output.read(expected.size()));
    return ok;
}

// Check the unchanged opt1 dispatch independently of the fusion switch.
static bool check_dispatch(int tile) {
    const int calls[][4] = {
        {32, 128, 784, 0}, {32, 64, 128, 0}, {32, 10, 64, 0},
        {64, 10, 32, 0}, {32, 64, 10, 1}, {128, 64, 32, 0},
        {32, 128, 64, 1}, {784, 128, 32, 0}
    };
    bool ok = true;
    for (int i = 0; i < 8; ++i) {
        const auto& c = calls[i];
        ok &= use_tiled(c[0], c[1], c[2], c[3] != 0, tile, GemmPolicy::Targeted) == (i == 6);
        ok &= use_tiled(c[0], c[1], c[2], c[3] != 0, tile, GemmPolicy::All);
        ok &= !use_tiled(c[0], c[1], c[2], c[3] != 0, tile, GemmPolicy::Naive);
    }
    for (int batch : {1, 7, 16, 32})
        ok &= use_tiled(batch, 128, 64, true, tile, GemmPolicy::Targeted) == (batch >= tile);
    std::cout << "Dispatch tile=" << tile << ": " << (ok ? "PASS" : "FAIL") << '\n';
    return ok;
}

// Independent FP64 reference: all four transpose combinations and tile tails.
static bool check_gemm_layouts(int tile) {
    const int shapes[][3] = {{1, 3, 5}, {17, 19, 23}, {32, 128, 64}};
    bool ok = true;
    for (const auto& shape : shapes) {
        const int m = shape[0], n = shape[1], k = shape[2];
        for (int flags = 0; flags < 4; ++flags) {
            const bool ta = flags & 1, tb = flags & 2;
            std::vector<float> a(static_cast<size_t>(m) * k), b(static_cast<size_t>(k) * n);
            for (size_t i = 0; i < a.size(); ++i)
                a[i] = (static_cast<int>((i * 13 + 5) % 41) - 20) / 41.0f;
            for (size_t i = 0; i < b.size(); ++i)
                b[i] = (static_cast<int>((i * 7 + 3) % 37) - 18) / 37.0f;
            std::vector<float> expected(static_cast<size_t>(m) * n);
            for (int row = 0; row < m; ++row) {
                for (int col = 0; col < n; ++col) {
                    double sum = 0.0;
                    for (int p = 0; p < k; ++p) {
                        const float av = ta ? a[static_cast<size_t>(p) * m + row]
                                            : a[static_cast<size_t>(row) * k + p];
                        const float bv = tb ? b[static_cast<size_t>(col) * k + p]
                                            : b[static_cast<size_t>(p) * n + col];
                        sum += static_cast<double>(av) * bv;
                    }
                    expected[static_cast<size_t>(row) * n + col] = static_cast<float>(sum);
                }
            }
            Buffer<float> da(a.size()), db(b.size()), dc(expected.size());
            da.upload(a.data(), a.size()); db.upload(b.data(), b.size());
            if (tile == 8) launch_tiled<8>(da.p, db.p, dc.p, m, n, k, ta, tb);
            else launch_tiled<16>(da.p, db.p, dc.p, m, n, k, ta, tb);
            LAUNCH_CHECK();
            CUDA(cudaDeviceSynchronize());
            const std::string label = "GEMM tile=" + std::to_string(tile) + " M/N/K=" +
                std::to_string(m) + "/" + std::to_string(n) + "/" + std::to_string(k) +
                " TA/TB=" + std::to_string(ta) + "/" + std::to_string(tb);
            ok &= compare(label, expected, dc.read(expected.size()));
        }
    }
    return ok;
}

// Exercise nonzero signed biases and both linear/ReLU epilogues. Include
// small and irregular outputs so a partial final 1-D block is checked too.
static bool check_forward_epilogue() {
    const int shapes[][3] = {{1, 3, 5}, {17, 19, 23}, {32, 128, 784}};
    bool ok = true;
    for (const auto& shape : shapes) {
        const int m = shape[0], n = shape[1], k = shape[2];
        std::vector<float> a(static_cast<size_t>(m) * k), w(static_cast<size_t>(k) * n), bias(n);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = (static_cast<int>((i * 11 + 1) % 31) - 15) / 31.0f;
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = (static_cast<int>((i * 7 + 3) % 37) - 18) / 37.0f;
        for (int j = 0; j < n; ++j) bias[j] = (j % 7 - 3) * 0.125f;
        std::vector<float> expected_z(static_cast<size_t>(m) * n);
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                double sum = 0.0;
                for (int p = 0; p < k; ++p)
                    sum += static_cast<double>(a[static_cast<size_t>(row) * k + p]) *
                           w[static_cast<size_t>(p) * n + col];
                expected_z[static_cast<size_t>(row) * n + col] = static_cast<float>(sum + bias[col]);
            }
        }
        Buffer<float> da(a.size()), dw(w.size()), db(bias.size());
        Buffer<float> dz(expected_z.size()), dout(expected_z.size());
        da.upload(a.data(), a.size()); dw.upload(w.data(), w.size()); db.upload(bias.data(), bias.size());
        for (bool relu : {false, true}) {
            std::vector<float> expected_out = expected_z;
            if (relu) for (auto& v : expected_out) v = std::max(v, 0.0f);
            forward_fused<<<grid_size(expected_z.size(), 128), 128>>>
                (da.p, dw.p, db.p, dz.p, dout.p, m, n, k, relu);
            LAUNCH_CHECK();
            CUDA(cudaDeviceSynchronize());
            std::string tag = "Fused forward M/N/K=" + std::to_string(m) + "/" +
                std::to_string(n) + "/" + std::to_string(k) + " relu=" + std::to_string(relu);
            ok &= compare(tag + " preactivation", expected_z, dz.read(expected_z.size()));
            ok &= compare(tag + " output", expected_out, dout.read(expected_out.size()));
        }
    }
    return ok;
}

// Independent FP64 reference for paired rows, odd input widths, incomplete
// blocks and partial batches. Test several legal 1-D block sizes as well.
static bool check_dw1_register2() {
    const int shapes[][3] = {{1, 3, 5}, {2, 33, 1}, {7, 5, 3},
                            {17, 19, 23}, {784, 128, 32}, {784, 128, 7}};
    bool ok = true;
    for (const auto& shape : shapes) {
        const int inputs = shape[0], outputs = shape[1], batch = shape[2];
        std::vector<float> x(static_cast<size_t>(batch) * inputs);
        std::vector<float> delta(static_cast<size_t>(batch) * outputs);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = (static_cast<int>((i * 11 + 5) % 41) - 20) / 41.0f;
        for (size_t i = 0; i < delta.size(); ++i)
            delta[i] = (static_cast<int>((i * 7 + 3) % 37) - 18) / 37.0f;
        std::vector<float> expected(static_cast<size_t>(inputs) * outputs);
        for (int row = 0; row < inputs; ++row) {
            for (int col = 0; col < outputs; ++col) {
                double sum = 0.0;
                for (int b = 0; b < batch; ++b)
                    sum += static_cast<double>(x[static_cast<size_t>(b) * inputs + row]) *
                           delta[static_cast<size_t>(b) * outputs + col];
                expected[static_cast<size_t>(row) * outputs + col] = static_cast<float>(sum);
            }
        }
        Buffer<float> dx(x.size()), dd(delta.size()), dout(expected.size());
        dx.upload(x.data(), x.size()); dd.upload(delta.data(), delta.size());
        size_t work = ((static_cast<size_t>(inputs) + 1) / 2) * outputs;
        for (int threads : {64, 128, 256}) {
            dw1_register2<<<grid_size(work, threads), threads>>>
                (dx.p, dd.p, dout.p, inputs, outputs, batch);
            LAUNCH_CHECK();
            CUDA(cudaDeviceSynchronize());
            std::string tag = "dW1 register2 M/N/K=" + std::to_string(inputs) + "/" +
                std::to_string(outputs) + "/" + std::to_string(batch) +
                " threads=" + std::to_string(threads);
            ok &= compare(tag, expected, dout.read(expected.size()));
        }
    }
    return ok;
}

static void make_directory(const std::string& path) {
    if (path.empty()) throw std::runtime_error("Empty output directory");
    for (size_t i = 1; i <= path.size(); ++i) {
        if (i != path.size() && path[i] != '/') continue;
        std::string part = path.substr(0, i);
        if (mkdir(part.c_str(), 0755) && errno != EEXIST)
            throw std::runtime_error("Cannot create directory: " + part);
    }
}

static int positive_int(const char* s, const char* name) {
    char* end = nullptr;
    errno = 0;
    long value = std::strtol(s, &end, 10);
    if (errno || end == s || *end || value < 1 || value > 1000000)
        throw std::runtime_error(std::string("Invalid ") + name);
    return static_cast<int>(value);
}

struct HostData {
    Dataset train{}, test{};
    int* indices = nullptr;
    ~HostData() { dataset_free(&train); dataset_free(&test); std::free(indices); }
};
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

// Measured SA placement: GPU N02, N15, N17. Other tasks execute on CPU.
struct SelectedNetwork : GpuNetwork {
    struct HostLayer {
        std::vector<float> w,b,z,a,delta,dw,db;
    };
    std::vector<HostLayer> h;
    std::vector<float> x, sample_loss;
    std::vector<unsigned char> y;
    std::vector<int> predicted;
    double sum_loss=0, sum_correct=0;

    SelectedNetwork(const Network& ref,int cap,int threads,int tile,GemmPolicy policy,
                    bool fusion,int rows)
        : GpuNetwork(ref,cap,threads,tile,policy,fusion,rows),
          x(cap*input_width),sample_loss(cap),y(cap),predicted(cap) {
        if (!fusion || rows!=2) throw std::runtime_error("SA validation requires fusion on and rows2");
        for (auto& g:layers)
            h.push_back({g.w.read(g.w.count),g.b.read(g.out),
                std::vector<float>(cap*g.out),std::vector<float>(cap*g.out),
                std::vector<float>(cap*g.out),std::vector<float>(g.in*g.out),
                std::vector<float>(g.out)});
    }
    static void mm(const std::vector<float>& a,const std::vector<float>& b,
                   std::vector<float>& c,int m,int n,int k,bool ta=false,bool tb=false) {
        for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
            float v=0;
            for(int t=0;t<k;++t) v+=a[ta?t*m+i:i*k+t]*b[tb?j*k+t:t*n+j];
            c[i*n+j]=v;
        }
    }
    void gather_cpu(const Dataset& d,const int* order,int offset,int batch) {
        for(int i=0;i<batch;++i) {
            int sample=order?order[offset+i]:offset+i;
            for(int j=0;j<input_width;++j)
                x[i*input_width+j]=d.images[sample*input_width+j];
            y[i]=d.labels[sample];
        }
    }
    void forward(int batch) {
        input.upload(x.data(),batch*input_width);
        layers[0].b.upload(h[0].b.data(),layers[0].out);
        auto& g=layers[0];
        forward_fused<<<grid_size(batch*g.out,threads),threads>>>
            (input.p,g.w.p,g.b.p,g.z.p,g.output.p,batch,g.out,g.in,true);
        LAUNCH_CHECK();
        CUDA(cudaMemcpy(h[0].z.data(),g.z.p,batch*g.out*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(h[0].a.data(),g.output.p,batch*g.out*sizeof(float),cudaMemcpyDeviceToHost));
        for(int l=1;l<3;++l) {
            auto& z=h[l];int in=layers[l].in,out=layers[l].out;
            for(int i=0;i<batch;++i) for(int j=0;j<out;++j) {
                float v=0;
                for(int k=0;k<in;++k) v+=h[l-1].a[i*in+k]*z.w[k*out+j];
                z.z[i*out+j]=v+z.b[j];
                z.a[i*out+j]=l==1?std::fmax(z.z[i*out+j],0.0f):z.z[i*out+j];
            }
        }
    }
    void loss(int batch) {
        for(int i=0;i<batch;++i) {
            const float* z=h[2].a.data()+i*classes;
            float mx=z[0];int p=0;
            for(int j=1;j<classes;++j) if(z[j]>mx){mx=z[j];p=j;}
            float sum=0;
            for(int j=0;j<classes;++j) sum+=std::exp(z[j]-mx);
            sample_loss[i]=mx+std::log(sum)-z[y[i]];
            predicted[i]=p;
            for(int j=0;j<classes;++j)
                h[2].delta[i*classes+j]=std::exp(z[j]-mx)/sum-(j==y[i]?1.0f:0.0f);
        }
    }
    void reset_metrics(){sum_loss=0;sum_correct=0;}
    void add_metrics(int batch){
        for(int i=0;i<batch;++i){sum_loss+=sample_loss[i];sum_correct+=predicted[i]==y[i];}
    }
    Metrics online_metrics(int count){return {sum_loss/count,sum_correct/count};}
    void backward(int batch) {
        for(int l=2;l>=0;--l) {
            int in=layers[l].in,out=layers[l].out;auto& z=h[l];
            const auto& a=l==0?x:h[l-1].a;
            if(l==0) {
                layers[0].delta.upload(z.delta.data(),batch*out);
                size_t work=((static_cast<size_t>(in)+1)/2)*out;
                dw1_register2<<<grid_size(work,threads),threads>>>
                    (input.p,layers[0].delta.p,layers[0].dw.p,in,out,batch);
                LAUNCH_CHECK();
            } else {
                for(int i=0;i<in;++i) {
                    float* row=z.dw.data()+i*out;std::fill_n(row,out,0.0f);
                    for(int b=0;b<batch;++b) for(int j=0;j<out;++j)
                        row[j]+=a[b*in+i]*z.delta[b*out+j];
                }
            }
            for(int j=0;j<out;++j){float sum=0;for(int b=0;b<batch;++b)sum+=z.delta[b*out+j];z.db[j]=sum;}
            if(l>0) {
                mm(z.delta,z.w,h[l-1].delta,batch,in,out,false,true);
                for(int j=0;j<batch*in;++j)
                    if(h[l-1].z[j]<=0)h[l-1].delta[j]=0;
            }
        }
    }
    void update(int batch,float lr) {
        sgd_update<<<grid_size(layers[0].w.count,threads),threads>>>
            (layers[0].w.p,layers[0].dw.p,layers[0].w.count,lr,1.0f/batch);
        LAUNCH_CHECK();
        for(int l=0;l<3;++l){
            if(l>0)for(size_t j=0;j<h[l].w.size();++j)h[l].w[j]-=lr*(1.0f/batch)*h[l].dw[j];
            for(size_t j=0;j<h[l].b.size();++j)h[l].b[j]-=lr*(1.0f/batch)*h[l].db[j];
        }
    }
    void sync_evaluation_parameters() {
        // Evaluation reuses Opt3's GPU-only evaluator, outside train timing.
        for(int l=0;l<3;++l){
            if(l>0)layers[l].w.upload(h[l].w.data(),h[l].w.size());
            layers[l].b.upload(h[l].b.data(),h[l].b.size());
        }
    }
};

static bool check_selected() {
    HostData host;
    if(dataset_load_mnist(&host.train,"../data/mnist/train-images-idx3-ubyte",
                         "../data/mnist/train-labels-idx1-ubyte"))
        throw std::runtime_error("Cannot load MNIST");
    bool ok=true;
    for(int batch:{1,7,32}) {
        CpuNetwork ref({784,128,64,10},39);
        GpuNetwork base(ref.n,batch,128,16,GemmPolicy::Targeted,true,2);
        SelectedNetwork selected(ref.n,batch,128,16,GemmPolicy::Targeted,true,2);
        DeviceDataset data(host.train);
        for(int step=0;step<2;++step) {
            gather(base,data,nullptr,step*batch,batch);
            selected.gather_cpu(host.train,nullptr,step*batch,batch);
            base.forward(batch);selected.forward(batch);
            base.loss(batch);selected.loss(batch);
            base.backward(batch);selected.backward(batch);
            for(int l=0;l<3;++l) {
                auto& g=base.layers[l];auto& h=selected.h[l];
                ok &= compare("SA output L"+std::to_string(l+1),g.output.read(batch*g.out),
                              std::vector<float>(h.a.begin(),h.a.begin()+batch*g.out));
                auto dw=l==0?selected.layers[0].dw.read(g.dw.count):h.dw;
                ok &= compare("SA dW L"+std::to_string(l+1),g.dw.read(g.dw.count),dw);
                ok &= compare("SA db L"+std::to_string(l+1),g.db.read(g.out),h.db);
            }
            base.update(batch,.01f);selected.update(batch,.01f);
            selected.sync_evaluation_parameters();
            for(int l=0;l<3;++l) {
                auto& g=base.layers[l];auto& s=selected.layers[l];
                ok &= compare("SA updated W",g.w.read(g.w.count),s.w.read(s.w.count));
                ok &= compare("SA updated b",g.b.read(g.out),s.b.read(s.out));
            }
        }
    }
    std::cout<<"SA hybrid overall: "<<(ok?"PASS":"FAIL")<<'\n';
    return ok;
}

static int train(int argc, char** argv, const cudaDeviceProp& prop) {
    if (argc > 11) throw std::runtime_error("Too many arguments; run --help");
    std::string data_dir = argc > 1 ? argv[1] : "../data/mnist";
    int epochs = argc > 2 ? positive_int(argv[2], "epochs") : 20;
    char* end = nullptr;
    float lr = argc > 3 ? std::strtof(argv[3], &end) : 0.01f;
    if (!std::isfinite(lr) || lr <= 0.0f || (argc > 3 && (end == argv[3] || *end)))
        throw std::runtime_error("Invalid learning rate");
    int batch = argc > 4 ? positive_int(argv[4], "batch size") : 32;
    std::string out_dir = argc > 5 ? argv[5] : "../outputs/cuda_opt3";
    int threads = argc > 6 ? positive_int(argv[6], "threads/block") : 128;
    if (threads > prop.maxThreadsPerBlock || threads % 32)
        throw std::runtime_error("threads/block must be a multiple of 32 within the device limit");
    int tile = argc > 7 ? positive_int(argv[7], "tile") : 16;
    if (tile != 8 && tile != 16) throw std::runtime_error("tile must be 8 or 16");
    if (tile * tile > prop.maxThreadsPerBlock)
        throw std::runtime_error("tile exceeds the device thread limit");
    std::string selected_policy = argc > 8 ? argv[8] : "targeted";
    GemmPolicy policy;
    if (selected_policy == "targeted") policy = GemmPolicy::Targeted;
    else if (selected_policy == "all") policy = GemmPolicy::All;
    else if (selected_policy == "naive") policy = GemmPolicy::Naive;
    else throw std::runtime_error("policy must be targeted, all, or naive");
    std::string fusion_arg = argc > 9 ? argv[9] : "on";
    if (fusion_arg != "on" && fusion_arg != "off")
        throw std::runtime_error("forward fusion must be on or off");
    const bool fusion = fusion_arg == "on";
    int dw1_rows = argc > 10 ? positive_int(argv[10], "dW1 rows/thread") : 2;
    if (dw1_rows != 1 && dw1_rows != 2)
        throw std::runtime_error("dW1 rows/thread must be 1 or 2");
    constexpr unsigned seed = 39u;
    auto total_start = Clock::now();
    HostData host;
    auto path = [&](const char* name) { return data_dir + "/" + name; };
    if (dataset_load_mnist(&host.train, path("train-images-idx3-ubyte").c_str(), path("train-labels-idx1-ubyte").c_str()) ||
        dataset_load_mnist(&host.test, path("t10k-images-idx3-ubyte").c_str(), path("t10k-labels-idx1-ubyte").c_str()))
        throw std::runtime_error("Dataset loading failed");
    if (host.train.rows != 28 || host.train.cols != 28 || host.test.rows != 28 || host.test.cols != 28)
        throw std::runtime_error("This baseline expects MNIST 28x28 images");
    int ntrain = 0;
    if (dataset_split_indices(host.train.count, 0.8f, seed, &host.indices, &ntrain))
        throw std::runtime_error("Dataset split failed");
    int nval = host.train.count - ntrain;
    if (batch > ntrain) throw std::runtime_error("batch size exceeds training sample count");
    CpuNetwork reference({784, 128, 64, 10}, seed);
    SelectedNetwork gpu(reference.n, batch, threads, tile, policy, fusion, dw1_rows);
    DeviceDataset train_data(host.train), test_data(host.test);
    Buffer<int> indices(host.train.count);
    indices.upload(host.indices, host.train.count);
    make_directory(out_dir);
    // Never overwrite this run's files. Use a different output folder to repeat.
    const std::string metric_path = out_dir + "/metrics.csv";
    if (std::ifstream(metric_path).good())
        throw std::runtime_error("Output metrics already exist; choose a new output directory");
    std::ofstream csv(metric_path);
    std::ofstream info(out_dir + "/run_info.txt");
    if (!csv || !info) throw std::runtime_error("Cannot create output files");
    info << "implementation=SA selected GPU N02 N15 N17 FP32\narchitecture=784,128,64,10\nseed=" << seed
         << "\nepochs=" << epochs << "\nlr=" << lr << "\nbatch=" << batch
         << "\nthreads=" << threads << "\ntile=" << tile << "\ngemm_policy=" << policy_name(policy)
         << "\nforward_fusion=" << fusion_arg
         << "\ndw1_rows_per_thread=" << dw1_rows
         << "\ndw1_register_override=" << (dw1_rows == 2 ? "on" : "off")
         << "\ntargeted_rule=transpose_B && M>=tile && N>=128 && K>=tile"
         << "\ntiled_kernel_threads_per_block=" << tile * tile
         << "\ntiled_kernel_shared_bytes_per_block=" << 2 * tile * (tile + 1) * sizeof(float)
         << "\ngpu=" << prop.name
         << "\nsource_cpu_commit=62e4aee6af94989494c78b25bf62a49c138df2fc\n";
    csv << "epoch,train_loss,train_accuracy,val_loss,val_accuracy,online_train_loss,train_gpu_ms,eval_wall_s,epoch_wall_s\n";
    std::cout << "Training " << ntrain << ", validation " << nval << ", test " << host.test.count
              << " | 28x28 | architecture 784-128-64-10\n"
              << "FP32; SGD lr=" << lr << "; batch=" << batch << "; seed=" << seed
              << "; 1-D threads/block=" << threads << "\n"
              << "Unfused GEMM policy=" << policy_name(policy)
              << "; forward fusion=" << fusion_arg << '\n'
              << "Kernels/training batch=" << (fusion ? 7 : 8) * gpu.layers.size() + 1
              << "; kernels/evaluation batch=" << (fusion ? 1 : 2) * gpu.layers.size() + 3 << '\n';
    if (policy != GemmPolicy::Naive) {
        std::cout << "Tiled kernel configuration: tile=" << tile
                  << "; block=(" << tile << ',' << tile << "), " << tile * tile << " threads"
                  << "; static shared/block=" << 2 * tile * (tile + 1) * sizeof(float) << " bytes\n";
    } else {
        std::cout << "Unfused GEMMs use naive: explicit shared/block=0 bytes.\n";
    }
    if (policy == GemmPolicy::Targeted)
        std::cout << "Targeted rule: transpose_B && M>=tile && N>=128 && K>=tile.\n"
                  << "For this network, only dA1 uses tiling when the shape meets the rule.\n";
    if (fusion)
        std::cout << "Forward: scalar GEMM+bias+activation in one kernel/layer, shared/block=0 bytes.\n";
    if (dw1_rows == 2) {
        const auto& first = gpu.layers.front();
        size_t work = ((static_cast<size_t>(first.in) + 1) / 2) * first.out;
        std::cout << "dW1: dw1_register2; outputs/thread=2; threads/block=" << threads
                  << "; grid blocks=" << grid_size(work, threads)
                  << "; explicit shared/block=0 bytes.\n";
    } else {
        std::cout << "dW1: existing opt2 GEMM dispatcher (rows/thread=1 control).\n";
    }

    // Warm up forward/backward kernels WITHOUT changing any weights. Inputs
    // are overwritten by the first real batch; every gradient is overwritten.
    gpu.gather_cpu(host.train, host.indices, 0, std::min(batch, ntrain));
    gpu.forward(std::min(batch, ntrain));
    gpu.loss(std::min(batch, ntrain));
    gpu.backward(std::min(batch, ntrain));
    CUDA(cudaDeviceSynchronize());
    unsigned state = seed + 1u;
    Event start, stop;
    auto training_start = Clock::now();
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        auto epoch_start = Clock::now();
        dataset_shuffle_indices(host.indices, ntrain, &state);
        indices.upload(host.indices, host.train.count);
        gpu.reset_metrics();
        // This event range includes gather, loss monitoring, forward, backward
        // and update, plus any device-idle gaps while the host submits work.
        // It excludes epoch index upload and all evaluation, not "GEMM only".
        CUDA(cudaEventRecord(start.e));
        for (int offset = 0; offset < ntrain; offset += batch) {
            int actual = std::min(batch, ntrain - offset);
            gpu.gather_cpu(host.train, host.indices, offset, actual);
            gpu.forward(actual);
            gpu.loss(actual);
            gpu.add_metrics(actual);
            gpu.backward(actual);
            gpu.update(actual, lr);
        }
        CUDA(cudaEventRecord(stop.e));
        CUDA(cudaEventSynchronize(stop.e));
        float train_ms = 0.0f;
        CUDA(cudaEventElapsedTime(&train_ms, start.e, stop.e));
        Metrics online = gpu.online_metrics(ntrain);
        auto eval_start = Clock::now();
        gpu.sync_evaluation_parameters();
        Metrics tr = evaluate(gpu, train_data, indices.p, 0, ntrain);
        Metrics val = evaluate(gpu, train_data, indices.p, ntrain, nval);
        double eval_s = seconds(eval_start), epoch_s = seconds(epoch_start);
        std::cout << std::fixed << std::setprecision(4)
                  << "Epoch " << epoch << '/' << epochs << " online_train_loss " << online.loss
                  << " train_acc " << std::setprecision(2) << 100 * tr.accuracy << '%'
                  << " val_loss " << std::setprecision(4) << val.loss
                  << " val_acc " << std::setprecision(2) << 100 * val.accuracy << '%'
                  << " train_GPU " << train_ms << "ms eval_wall " << eval_s
                  << "s epoch_wall " << epoch_s << "s\n";
        csv << std::setprecision(10) << epoch << ',' << tr.loss << ',' << tr.accuracy
            << ',' << val.loss << ',' << val.accuracy << ',' << online.loss
            << ',' << train_ms << ',' << eval_s << ',' << epoch_s << '\n';
        csv.flush();
        if (!csv) throw std::runtime_error("Writing metrics failed");
    }
    double train_eval_s = seconds(training_start);
    auto test_start = Clock::now();
    Metrics test = evaluate(gpu, test_data, nullptr, 0, host.test.count);
    double test_s = seconds(test_start);
    std::cout << std::setprecision(4) << "Test loss " << test.loss
              << " | test accuracy " << std::setprecision(2) << 100 * test.accuracy << "%\n";
    info << std::setprecision(12) << "test_loss=" << test.loss << "\ntest_accuracy=" << test.accuracy
         << "\ntrain_and_epoch_evaluation_wall_s=" << train_eval_s
         << "\nfinal_test_wall_s=" << test_s << '\n';
    std::ofstream predictions(out_dir + "/predictions.csv");
    if (!predictions) throw std::runtime_error("Cannot create predictions.csv");
    predictions << "index,true_label,predicted_label,correct\n";
    int count = std::min(100, host.test.count);
    for (int offset = 0; offset < count; offset += batch) {
        int actual = std::min(batch, count - offset);
        gather(static_cast<GpuNetwork&>(gpu), test_data, nullptr, offset, actual);
        static_cast<GpuNetwork&>(gpu).forward(actual);
        static_cast<GpuNetwork&>(gpu).loss(actual);
        auto pred = gpu.predictions.read(actual);
        for (int i = 0; i < actual; ++i) {
            int id = offset + i, label = host.test.labels[id];
            predictions << id << ',' << label << ',' << pred[i] << ',' << (pred[i] == label) << '\n';
        }
    }
    CUDA(cudaDeviceSynchronize());
    double total_s = seconds(total_start);
    info << "total_wall_s_before_cleanup=" << total_s << '\n';
    if (!predictions || !info) throw std::runtime_error("Writing results failed");
    std::cout << "Train + epoch evaluations wall: " << train_eval_s << "s\n"
              << "Final test wall: " << test_s << "s\n"
              << "Total wall before cleanup (includes loading/setup/warm-up/export): " << total_s << "s\n"
              << "Saved results under " << out_dir << '\n'
              << "This version does not yet save model weights or resume training.\n";
    return 0;
}

int main(int argc, char** argv) {
    std::cout << "SA TRAINING: GPU N02,N15,N17; other nodes CPU. Evaluation GPU-only.\n";

    std::cout << std::unitbuf;
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Usage:\n  ./fnn_cuda_opt3 --check\n"
                      << "  ./fnn_cuda_opt3 [data_dir] [epochs] [lr] [batch] [output_dir] [threads] [tile] [policy] [fusion] [dw1_rows]\n"
                      << "Defaults: ../data/mnist 20 0.01 32 ../outputs/cuda_opt3 128 16 targeted on 2\n"
                      << "Tiles: 8 or 16. Policies: targeted, all, naive.\n"
                      << "Fusion: on or off. Policy controls unfused GEMMs; fused forward always uses scalar GEMM.\n"
                      << "dW1 rows/thread: 1 or 2. Mode 2 overrides only first-layer dW dispatch.\n"
                      << "Compare targeted/on/1 (opt2 control) against targeted/on/2 (opt3).\n"
                      << "targeted selects only dA1 for the fixed network (shape permitting).\n"
                      << "threads controls 1-D kernels; tiled GEMMs use tile*tile threads.\n";
            return 0;
        }
        int device = 0;
        CUDA(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop, device));
        std::cout << "GPU: " << prop.name << " | CC " << prop.major << '.' << prop.minor
                  << " | SMs " << prop.multiProcessorCount << '\n';
        if (argc == 2 && std::string(argv[1]) == "--check-selected")
            return check_selected() ? 0 : 2;
        if (argc == 2 && std::string(argv[1]) == "--check") {
            bool ok = true;
            ok &= check_dw1_register2();
            ok &= check_forward_epilogue();
            for (int tile : {8, 16}) {
                ok &= check_dispatch(tile);
                ok &= check_gemm_layouts(tile);
                for (int dw1_rows : {1, 2}) {
                    for (bool fusion : {false, true}) {
                        ok &= check_case({7, 5, 4, 3}, 8, 7, 128, tile, GemmPolicy::All, fusion, dw1_rows);
                        ok &= check_case({17, 19, 13, 10}, 32, 17, 128, tile, GemmPolicy::All, fusion, dw1_rows);
                        for (int batch : {1, 7, 32}) {
                            ok &= check_case({784, 128, 64, 10}, 32, batch, 128, tile, GemmPolicy::All, fusion, dw1_rows);
                            ok &= check_case({784, 128, 64, 10}, 32, batch, 128, tile, GemmPolicy::Targeted, fusion, dw1_rows);
                        }
                    }
                }
            }
            CUDA(cudaDeviceSynchronize());
            std::cout << "Overall CPU/GPU check: " << (ok ? "PASS" : "FAIL") << '\n';
            return ok ? 0 : 2;
        }
        return train(argc, argv, prop);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
