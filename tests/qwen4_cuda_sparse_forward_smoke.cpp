#include "../src/qwen4/sparse_forward.h"
#include "../src/qwen4/cuda_backend.h"
#include <cuda_runtime.h>
#include <cstdio>
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<typename T>struct Buffer{
    T* d=nullptr;
    explicit Buffer(size_t n,T value=T{}){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));
        std::vector<T> h(n,value);check(cudaMemcpy(d,h.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    ~Buffer(){cudaFree(d);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
static void run(int device,qwen4::Kv16 format){
    using namespace qwen4;
    SparseForwardShape s{1,1,1,2,2,1,2,2,2,1,10000,1e-6f,1.f,IndexTies::exact_budget};
    CudaBackend backend;KvCache cache(backend,device,{1,6,1,2,format},48);
    Buffer<uint16_t> zero(2),one(2,0x3f80),norm(2),ring(4),pooled(6),k16(2),v16(2);
    SparseForwardWeights w{zero.d,zero.d,one.d,zero.d,one.d,zero.d,zero.d,norm.d,norm.d,norm.d,norm.d};
    Buffer<float> input(1,1.f),out(1),q(2),k(2),v(2),gate(2),qr(2),kr(2),iq(2),ik(2),iqr(2),
                  scores(3),attn(2),weighted(2),prob(6);
    Buffer<int> ids(6);
    SparseForwardScratch t{q.d,k.d,v.d,gate.d,qr.d,kr.d,iq.d,ik.d,iqr.d,scores.d,attn.d,weighted.d,prob.d,
                           k16.d,v16.d,ids.d,6};
    for(int p=0;p<6;++p){
        sparse_forward(s,w,t,{ring.d,pooled.d,4,6},cache,0,input.d,out.d,nullptr);
        float y=0;check(cudaMemcpy(&y,out.d,sizeof(y),cudaMemcpyDeviceToHost));
        if(!std::isfinite(y)||std::fabs(y-1.f)>1e-5f||cache.view(0).committed_rows!=p+1)
            throw std::runtime_error("integrated sparse mixer mismatch");
    }
}
int main(){
    int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||n==0)return 77;
    for(int i=0;i<n;++i){check(cudaSetDevice(i));run(i,qwen4::Kv16::fp16);run(i,qwen4::Kv16::bf16);
        std::printf("GPU %d: sparse forward smoke passed\n",i);}
}
