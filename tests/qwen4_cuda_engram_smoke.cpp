#include "../src/qwen4/engram_compute.h"
#include <cuda_runtime.h>
#include <cstdio>
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<typename T>struct Buf{
    std::vector<T> h;T* d=nullptr;
    explicit Buf(size_t n):h(n){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));}
    ~Buf(){cudaFree(d);}
    Buf(const Buf&)=delete;Buf& operator=(const Buf&)=delete;
    void upload(){check(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void compare(){
        std::vector<T> actual(h.size());check(cudaMemcpy(actual.data(),d,actual.size()*sizeof(T),cudaMemcpyDeviceToHost));
        for(size_t i=0;i<h.size();++i)if(!std::isfinite(actual[i])||
            std::fabs(actual[i]-h[i])>0.002f*(1+std::fabs(h[i])))throw std::runtime_error("Engram mismatch");
    }
};
static void weights(Buf<uint16_t>& b,int seed){
    for(size_t i=0;i<b.h.size();++i)b.h[i]=qwen4::bf16_round((int((i+i/17+seed)%7)-3)*0.03125f);
    b.upload();
}
static void run(qwen4::EngramShape s){
    using namespace qwen4;
    const int rw=s.width();
    Buf<uint16_t> emb(s.embedding),key(size_t(rw)*s.embedding),value(size_t(s.hidden)*s.embedding),
        nk(rw),nq(rw),nc(rw),cw(rw*s.taps);
    weights(key,1);weights(value,2);weights(nk,3);weights(nq,4);weights(nc,5);weights(cw,6);
    Buf<float> r(rw),hist(rw*s.history_rows()),e(s.embedding),k(rw),v(s.hidden),g(rw),n(rw);
    for(int i=0;i<rw;++i)r.h[i]=(i%7-3)*0.125f;
    r.upload();hist.upload();
    EngramWeights hw{key.h.data(),value.h.data(),nk.h.data(),nq.h.data(),nc.h.data(),cw.h.data()},
                  dw{key.d,value.d,nk.d,nq.d,nc.d,cw.d};
    EngramScratch ht{e.h.data(),k.h.data(),v.h.data(),g.h.data(),n.h.data()},dt{e.d,k.d,v.d,g.d,n.d};
    for(int step=0;step<s.history_rows()+2;++step){
        weights(emb,step);
        engram_reference(s,hw,ht,emb.h.data(),r.h.data(),hist.h.data());
        engram_apply(s,dw,dt,emb.d,r.d,hist.d,nullptr);
        check(cudaDeviceSynchronize());r.compare();hist.compare();
    }
}
int main(){
    int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||!n)return 77;
    for(int i=0;i<n;++i){check(cudaSetDevice(i));run({17,2,13,4,3,1e-6f,1.f});
        std::printf("GPU %d: Engram compute passed\n",i);}
}
