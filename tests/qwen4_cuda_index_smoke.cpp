#include "../src/qwen4/sparse_index.h"
#include <cuda_runtime.h>
#include <cstdio>
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<typename T> struct Buffer{
    std::vector<T> h;T* d=nullptr;
    explicit Buffer(size_t n):h(n){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));}
    ~Buffer(){cudaFree(d);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void upload(){check(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void download(){check(cudaMemcpy(h.data(),d,h.size()*sizeof(T),cudaMemcpyDeviceToHost));}
};
static void run(qwen4::IndexShape s){
    using namespace qwen4;
    const int n=s.complete_blocks();
    Buffer<float> q(static_cast<size_t>(s.heads)*s.dim),scores(n);
    Buffer<uint16_t> keys(static_cast<size_t>(n)*s.dim);
    const uint16_t p[]={0x3e00,0xbe00,0x3e80,0xbe80,0};
    for(size_t i=0;i<keys.h.size();++i)keys.h[i]=p[(i+i/13)%5];
    for(size_t i=0;i<q.h.size();++i)q.h[i]=(static_cast<int>(i%11)-5)*0.25f;
    q.upload();keys.upload();
    const auto expected=index_scores_reference(s,q.h.data(),keys.h.data());
    index_scores(s,q.d,keys.d,scores.d,nullptr);
    check(cudaDeviceSynchronize());scores.download();
    for(size_t i=0;i<scores.h.size();++i)
        if(!std::isfinite(scores.h[i])||std::fabs(scores.h[i]-expected[i])>1e-5f+1e-5f*std::fabs(expected[i]))
            throw std::runtime_error("index score mismatch");
    const auto ids=index_select(s,scores.h,IndexTies::exact_budget);
    if(ids.empty()||ids.back()>s.position)throw std::runtime_error("invalid causal selection");
    keys.h[0]=0x7fc1;keys.upload();
    index_scores(s,q.d,keys.d,scores.d,nullptr);
    check(cudaDeviceSynchronize());scores.download();
    if(!std::isnan(scores.h[0]))throw std::runtime_error("nonfinite score not signaled");
}
int main(){
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||count==0)return 77;
    for(int i=0;i<count;++i){
        check(cudaSetDevice(i));run({2,7,4,3,30});run({4,128,4,512,8194});
        std::printf("GPU %d: sparse index score smoke passed\n",i);
    }
}
