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
