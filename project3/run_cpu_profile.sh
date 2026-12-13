#!/usr/bin/env bash
set -euo pipefail
# Run from FNN/cuda_opt3. Original source and executables are left in place.
cd "$(dirname "$0")"
project_root=$PWD
opt3="$project_root/../project2/cuda_03_register_reuse"
make -C "$opt3"

work=$(mktemp -d)
out="$project_root/outputs/p3_cpu_nodes_$(date +%Y%m%d_%H%M%S)"
if [[ ${1:-} == --build-only ]]; then
    out=$(mktemp -d)
    echo "Build directory: $out"
else
    mkdir "$out"
fi
cat > "$work/profile.cu" <<'CPP'
#define main opt3_original_main
#include "fnn_cuda_opt3.cu"
#undef main
#include <functional>
#include <numeric>

// Single-thread CPU candidates, using the same tensor layout as GPU buffers.
static void cpu_gemm(const std::vector<float>& a, const std::vector<float>& b,
                     std::vector<float>& c, int m, int n, int k,
                     bool ta = false, bool tb = false) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0;
            for (int t = 0; t < k; ++t)
                sum += a[ta ? t*m+i : i*k+t] * b[tb ? j*k+t : t*n+j];
            c[i*n+j] = sum;
        }
    }
}

static bool profile(std::ofstream& csv, int id, const std::string& name,
                    const std::function<void()>& task, std::vector<float>& out,
                    const std::vector<float>& expected) {
    task();
    bool ok = compare(name, expected, out);
    if (!ok) return false;
    std::vector<double> times;
    for (int trial = 0; trial < 220; ++trial) {
        auto start = Clock::now();
        task();
        asm volatile("" : : "r"(out.data()) : "memory");
        auto stop = Clock::now();
        if (trial >= 20)
            times.push_back(std::chrono::duration<double, std::micro>(stop-start).count());
    }
    double mean = std::accumulate(times.begin(), times.end(), 0.0)/times.size();
    std::sort(times.begin(), times.end());
    csv << 'N' << std::setw(2) << std::setfill('0') << id << std::setfill(' ')
        << ',' << name << ',' << std::setprecision(12) << mean << ','
        << (times[99]+times[100])/2 << ',' << times[189] << ",200,PASS\n";
    csv.flush();
    std::cout << "N" << id << " " << name << " mean_us=" << mean << '\n';
    return true;
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Expected output CSV path");
        std::ofstream csv(argv[1]);
        if (!csv) throw std::runtime_error("Cannot open CSV");
        csv << "node,task,cpu_mean_us,cpu_median_us,cpu_p95_us,n,check\n";
        constexpr int batch = 32;
        HostData host;
        if (dataset_load_mnist(&host.train, "../data/mnist/train-images-idx3-ubyte",
                "../data/mnist/train-labels-idx1-ubyte"))
            throw std::runtime_error("Cannot load MNIST");
        if (host.train.rows != 28 || host.train.cols != 28)
            throw std::runtime_error("Expected 28x28 images");
        int ntrain = 0;
        if (dataset_split_indices(host.train.count, 0.8f, 39, &host.indices, &ntrain)
                || ntrain < batch) throw std::runtime_error("Invalid training split");
        unsigned state = 40;
        dataset_shuffle_indices(host.indices, ntrain, &state);
        CpuNetwork reference({784,128,64,10},39);
        GpuNetwork gpu(reference.n,batch,128,16,GemmPolicy::Targeted,true,2);
        DeviceDataset data(host.train);
        Buffer<int> indices(host.train.count);
        indices.upload(host.indices,host.train.count);
        gather(gpu,data,indices.p,0,batch);
        gpu.forward(batch);
        gpu.loss(batch);
        gpu.reset_metrics();
        gpu.add_metrics(batch);
        gpu.backward(batch);
        CUDA(cudaDeviceSynchronize());
        auto x = gpu.input.read(batch*784);
        auto labels = gpu.labels.read(batch);
        auto losses = gpu.losses.read(batch);
        auto predictions = gpu.predictions.read(batch);
        auto totals = gpu.totals.read(2);
        struct LayerSnapshot {
            std::vector<float> w,b,z,a,delta,dw,db;
        };
        std::vector<LayerSnapshot> h;
        for (auto& g : gpu.layers)
            h.push_back({g.w.read(g.w.count),g.b.read(g.out),g.z.read(batch*g.out),
                g.output.read(batch*g.out),g.delta.read(batch*g.out),
                g.dw.read(g.dw.count),g.db.read(g.out)});
        gpu.update(batch,0.01f);
        CUDA(cudaDeviceSynchronize());
        bool ok = true;

        // N01 packs the images and labels into a comparison buffer.
        std::vector<float> packed(batch*784+batch), packed_expected = x;
        for (auto y : labels) packed_expected.push_back(float(y));
        ok &= profile(csv,1,"Gather",[&] {
            for (int b=0;b<batch;++b) {
                int sample = host.indices[b];
                for (int j=0;j<784;++j)
                    packed[b*784+j]=host.train.images[sample*784+j];
                packed[batch*784+b]=float(host.train.labels[sample]);
            }
        },packed,packed_expected);

        for (int l=0;l<3;++l) {
            int in=gpu.layers[l].in, width=gpu.layers[l].out;
            const auto& a=l==0?x:h[l-1].a;
            // Store both z and activation, as the fused GPU forward does.
            std::vector<float> out(2*batch*width), expected=h[l].z;
            expected.insert(expected.end(),h[l].a.begin(),h[l].a.end());
            ok &= profile(csv,2+l,"Forward L"+std::to_string(l+1),[&] {
                for (int b=0;b<batch;++b)
                    for (int j=0;j<width;++j) {
                        float sum=0;
                        for (int k=0;k<in;++k) sum+=a[b*in+k]*h[l].w[k*width+j];
                        float z=sum+h[l].b[j];
                        out[b*width+j]=z;
                        out[batch*width+b*width+j]=l<2?std::fmax(z,0.0f):z;
                    }
            },out,expected);
        }

        std::vector<float> loss_out(batch*10+2*batch), loss_expected=h[2].delta;
        loss_expected.insert(loss_expected.end(),losses.begin(),losses.end());
        for (int p : predictions) loss_expected.push_back(float(p));
        ok &= profile(csv,5,"Loss and output delta",[&] {
            for (int b=0;b<batch;++b) {
                const float* z=h[2].a.data()+b*10;
                float maxv=z[0]; int predicted=0;
                for (int j=1;j<10;++j) if (z[j]>maxv) {maxv=z[j];predicted=j;}
                float sum=0;
                for (int j=0;j<10;++j) sum+=std::exp(z[j]-maxv);
                for (int j=0;j<10;++j)
                    loss_out[b*10+j]=std::exp(z[j]-maxv)/sum-(j==labels[b]?1.0f:0.0f);
                loss_out[batch*10+b]=maxv+std::log(sum)-z[labels[b]];
                loss_out[batch*11+b]=float(predicted);
            }
        },loss_out,loss_expected);
        // Zero initial totals represent this batch's monitoring contribution.
        std::vector<float> metric_out(2), metric_expected={float(totals[0]),float(totals[1])};
        ok &= profile(csv,6,"Metrics",[&] {
            double loss=0,correct=0;
            for (int b=0;b<batch;++b) {loss+=losses[b];correct+=predictions[b]==labels[b];}
            metric_out[0]=float(loss); metric_out[1]=float(correct);
        },metric_out,metric_expected);

        int id=7;
        for (int l=2;l>=0;--l) {
            int in=gpu.layers[l].in, width=gpu.layers[l].out;
            const auto& a=l==0?x:h[l-1].a;
            std::vector<float> dw(in*width), db(width);
            ok &= profile(csv,id++,"dW"+std::to_string(l+1),[&] {
                // Same loop organization as the earlier C1 candidate.
                for (int i=0;i<in;++i) {
                    float* row=dw.data()+i*width;
                    std::fill_n(row,width,0.0f);
                    for (int b=0;b<batch;++b)
                        for (int j=0;j<width;++j)
                            row[j]+=a[b*in+i]*h[l].delta[b*width+j];
                }
            },dw,h[l].dw);
            ok &= profile(csv,id++,"db"+std::to_string(l+1),[&] {
                for (int j=0;j<width;++j) {
                    float sum=0;
                    for (int b=0;b<batch;++b) sum+=h[l].delta[b*width+j];
                    db[j]=sum;
                }
            },db,h[l].db);
            if (l>0) {
                Buffer<float> raw_gpu(batch*in);
                Buffer<float> old_gpu_weights(h[l].w.size());
                old_gpu_weights.upload(h[l].w.data(),h[l].w.size());
                gpu.gemm(gpu.layers[l].delta.p,old_gpu_weights.p,raw_gpu.p,
                         batch,in,width,false,true);
                auto raw=raw_gpu.read(batch*in);
                std::vector<float> propagated(batch*in), masked(batch*in);
                ok &= profile(csv,id++,"dA"+std::to_string(l),[&] {
                    cpu_gemm(h[l].delta,h[l].w,propagated,batch,in,width,false,true);
                },propagated,raw);
                ok &= profile(csv,id++,"ReLU backward L"+std::to_string(l),[&] {
                    for (int j=0;j<batch*in;++j)
                        masked[j]=h[l-1].z[j]<=0?0.0f:raw[j];
                },masked,h[l-1].delta);
            }
        }

        for (int l=0;l<3;++l) {
            std::vector<float> weight=h[l].w,bias=h[l].b;
            auto expected_w=gpu.layers[l].w.read(weight.size());
            auto expected_b=gpu.layers[l].b.read(bias.size());
            ok &= profile(csv,17+2*l,"SGD W"+std::to_string(l+1),[&] {
                // Original values supplied on each call for repeatability.
                for (size_t j=0;j<weight.size();++j)
                    weight[j]=h[l].w[j]-0.01f*(1.0f/batch)*h[l].dw[j];
            },weight,expected_w);
            ok &= profile(csv,18+2*l,"SGD b"+std::to_string(l+1),[&] {
                for (size_t j=0;j<bias.size();++j)
                    bias[j]=h[l].b[j]-0.01f*(1.0f/batch)*h[l].db[j];
            },bias,expected_b);
        }
        std::cout << "CPU profile overall: " << (ok?"PASS":"FAIL") << '\n';
        return ok?0:2;
    } catch (const std::exception& e) {
        std::cerr << "CPU profile error: " << e.what() << '\n';
        return 1;
    }
}
CPP
nvcc -O3 -Xcompiler -O3 -std=c++17 -arch=sm_87 -I"$opt3" -I"$project_root/../project2/cpu/include" \
    "$work/profile.cu" "$opt3"/build/dataset.o "$opt3"/build/network.o "$opt3"/build/layer.o \
    "$opt3"/build/activation.o "$opt3"/build/loss.o -o "$work/profile"
cp "$work/profile.cu" "$out/profile.cu"
g++ --version > "$out/compiler.txt"
sha256sum "$opt3/fnn_cuda_opt3.cu" "$out/profile.cu" > "$out/source_sha256.txt"
if [[ ${1:-} == --build-only ]]; then cp "$work/profile" "$out/profile"; exit 0; fi
"$work/profile" "$out/cpu_nodes.csv" | tee "$out/checks.log"
echo "Saved CPU measurements to $out/cpu_nodes.csv"
