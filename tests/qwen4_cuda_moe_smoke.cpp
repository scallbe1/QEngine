#include "../src/qwen4/bf16_moe.h"
#include "../src/qwen4/moe_routing_reference.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

static void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
template <typename T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&data), n*sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(data, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
};
static void run(int h, int m) {
    constexpr int count = 3;
    const size_t n = static_cast<size_t>(h)*m;
    const uint16_t pattern[] = {0x3d80, 0xbd80, 0x3e00, 0xbe00, 0};
    std::vector<uint16_t> gate(n*count), up(n*count), down(n*count);
    std::vector<float> input(h), expected(h,0.f), actual(h);
    for (size_t i=0; i<gate.size(); ++i) {
        gate[i]=pattern[(i+i/13)%5]; up[i]=pattern[(i*3+i/17)%5];
        down[i]=pattern[(i*7+i/23)%5];
    }
    for (int i=0; i<h; ++i) input[i]=(i%11-5)*0.0625f;
    const auto route=qwen4::route_logits({2.f,1.f},2,qwen4::RoutingPolicy::normalized_topk);
    const float shared=qwen4::shared_gate_sigmoid(-0.5f);
    Buffer<uint16_t> g(n*count), u(n*count), d(n*count);
    Buffer<float> x(h), mid(m), tmp(h), out(h);
    g.upload(gate); u.upload(up); d.upload(down); x.upload(input);
    std::vector<qwen4::SelectedExpert> selected;
    auto add=[&](int id,float weight) {
        const size_t offset=id*n;
        selected.push_back({{g.data+offset,u.data+offset,d.data+offset},weight});
        const auto y=qwen4::reference_expert(gate.data()+offset,up.data()+offset,
                                             down.data()+offset,input.data(),h,m);
        for (int i=0;i<h;++i) expected[i]=std::fma(weight,y[i],expected[i]);
    };
    for (const auto& e:route) add(e.id,e.weight);
    add(2,shared);
    qwen4::bf16_moe_selected(selected,x.data,mid.data,tmp.data,out.data,h,m,nullptr);
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(actual.data(),out.data,h*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i=0;i<h;++i)
        if (!std::isfinite(actual[i]) || std::fabs(actual[i]-expected[i])>0.0002f+0.0002f*std::fabs(expected[i]))
            throw std::runtime_error("MoE numerical mismatch");
}
int main() {
    int count=0;
    if (cudaGetDeviceCount(&count)!=cudaSuccess || count==0) return 77;
    for (int i=0;i<count;++i) {
        check(cudaSetDevice(i));
        run(17,13); run(2048,512);
        std::printf("GPU %d: selected BF16 MoE smoke passed\n",i);
    }
}
