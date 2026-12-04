#include "../src/qwen4/token_io.h"
#include <cuda_runtime.h>
#include <cstdio>
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<typename T>struct Buf{
    std::vector<T> h;T* d=nullptr;
    explicit Buf(size_t n):h(n){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));}
    ~Buf(){cudaFree(d);}
    Buf(const Buf&)=delete;Buf& operator=(const Buf&)=delete;
    void upload(){check(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void compare(float tol){
        std::vector<T> actual(h.size());check(cudaMemcpy(actual.data(),d,actual.size()*sizeof(T),cudaMemcpyDeviceToHost));
        for(size_t i=0;i<h.size();++i)if(!std::isfinite(actual[i])||
            std::fabs(actual[i]-h[i])>tol*(1+std::fabs(h[i])))throw std::runtime_error("token IO mismatch");
    }
};
static void run(qwen4::TokenShape s,int rank){
    using namespace qwen4;
    HcShape hc{s.hidden,s.branches,rank,1e-6f,1.f};
    Buf<uint16_t> table(size_t(s.vocab)*s.hidden),head(table.h.size()),norm(s.width()),down(size_t(rank)*s.width()),up(size_t(s.width())*rank);
    for(size_t i=0;i<table.h.size();++i){
        table.h[i]=bf16_round((int(i%11)-5)*0.125f);
        head.h[i]=bf16_round((int((i+i/13)%7)-3)*0.03125f);
    }
    table.upload();head.upload();norm.upload();down.upload();up.upload();
    Buf<float> residual(s.width()),mixed(s.hidden),n(s.width()),d(rank),l(rank),g(s.width()),logits(s.vocab);
    const int token=s.vocab-1;
    embed_reference(s,table.h.data(),token,residual.h.data());
    embed_token(s,table.d,token,residual.d,nullptr);residual.compare(0.f);
    hc_read_reference(hc,{norm.h.data(),down.h.data(),up.h.data()},
        {n.h.data(),d.h.data(),l.h.data(),g.h.data()},residual.h.data(),mixed.h.data(),nullptr,false);
    vocabulary_reference(s,head.h.data(),0,s.vocab,mixed.h.data(),logits.h.data());
    token_logits(s,hc,{norm.d,down.d,up.d},{n.d,d.d,l.d,g.d},residual.d,mixed.d,head.d,
        0,s.vocab,logits.d,nullptr);
    check(cudaDeviceSynchronize());mixed.compare(0.008f);logits.compare(0.008f);
}
int main(){
    int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||!n)return 77;
    for(int i=0;i<n;++i){check(cudaSetDevice(i));run({17,2,13},7);run({2048,4,1024},256);
        std::printf("GPU %d: token IO passed\n",i);}
}
