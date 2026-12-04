#include "../src/qwen4/transformer_block.h"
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
static void run(){
    using namespace qwen4;
    HcShape s{1,1,1,1e-6f,1.f};
    Buffer<uint16_t> norm(1),down(2),up(1),router(2),zero(1),one(1,0x3f80),qkv(3,0x3f80),conv(12);
    // Zero convolution => zero DeltaNet output; zero expert weights =>
    // zero MoE output. Residual must remain exactly 1 across both writes.
    HcWeights hc{norm.d,down.d,up.d};
    BlockWeights w{hc,hc,router.d,{{zero.d,zero.d,zero.d},{zero.d,zero.d,zero.d}},
                   nullptr,{},1,1,RoutingPolicy::normalized_topk};
    Buffer<float> residual(1,1.f),n(1),d(2),l(1),g(1),mixed(1),inj(1),out(1),logits(2),mid(1),expert(1);
    BlockScratch t{{n.d,d.d,l.d,g.d},mixed.d,inj.d,out.d,logits.d,mid.d,expert.d};
    Buffer<float> A(1),dt(1),history(9),state(1),p(3),c(3),a(1),b(1),z(1),q(1),k(1),dec(1),beta(1),r(1),gated(1);
    DeltaBlockMixer m{{1,{1,1,1,1}},
        {qkv.d,conv.d,zero.d,zero.d,zero.d,one.d,one.d,A.d,dt.d},
        {p.d,c.d,a.d,b.d,z.d,q.d,k.d,dec.d,beta.d,r.d,gated.d},history.d,state.d,1e-6f};
    BlockProgress progress;
    for(int i=0;i<3;++i){
        transformer_block(s,w,t,m,progress,i,residual.d,nullptr);
        float value=0;check(cudaMemcpy(&value,residual.d,sizeof(value),cudaMemcpyDeviceToHost));
        if(value!=1.f||progress.next_position!=i+1||progress.poisoned)
            throw std::runtime_error("transformer block smoke mismatch");
    }
}
int main(){
    int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||n==0)return 77;
    for(int i=0;i<n;++i){check(cudaSetDevice(i));run();std::printf("GPU %d: block smoke passed\n",i);}
}
