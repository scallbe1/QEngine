#include "../src/qwen4/delta_forward.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
static void check(cudaError_t s) {
    if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
template<typename T> struct Buffer {
    std::vector<T> h;
    T* d=nullptr;
    explicit Buffer(size_t n):h(n){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));}
    ~Buffer(){cudaFree(d);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void upload(){check(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void compare(){
        std::vector<T> v(h.size());
        check(cudaMemcpy(v.data(),d,v.size()*sizeof(T),cudaMemcpyDeviceToHost));
        for(size_t i=0;i<v.size();++i)
            if(!std::isfinite(v[i])||std::fabs(v[i]-h[i])>2e-4f+2e-4f*std::fabs(h[i]))
                throw std::runtime_error("DeltaNet forward mismatch");
    }
};
static void weights(Buffer<uint16_t>& b,int seed) {
    const uint16_t p[]={0x3d80,0xbd80,0x3e00,0xbe00,0};
    for(size_t i=0;i<b.h.size();++i)b.h[i]=p[(i+i/13+seed)%5];
    b.upload();
}
static void run(qwen4::DeltaForwardShape s) {
    using namespace qwen4;
    const int H=s.hidden,C=s.channels(),V=s.v(),Q=s.qk(),N=s.recurrent.value_heads,D=s.recurrent.value_dim;
    Buffer<uint16_t> qkv(size_t(C)*H),conv(4*C),wa(N*H),wb(N*H),wz(size_t(V)*H),norm(D),wo(size_t(H)*V);
    weights(qkv,0);weights(conv,1);weights(wa,2);weights(wb,3);weights(wz,4);weights(wo,1);
    std::fill(norm.h.begin(),norm.h.end(),0x3f80);norm.upload();
    Buffer<float> A(N),dt(N),input(H),hist(3*C),state(size_t(V)*s.recurrent.key_dim),out(H);
    std::fill(A.h.begin(),A.h.end(),-0.5f);A.upload();dt.upload();hist.upload();state.upload();
    Buffer<float> p(C),c(C),a(N),b(N),z(V),q(Q),k(Q),dec(N),beta(N),r(V),g(V);
    DeltaForwardWeights hw{qkv.h.data(),conv.h.data(),wa.h.data(),wb.h.data(),wz.h.data(),norm.h.data(),wo.h.data(),A.h.data(),dt.h.data()};
    DeltaForwardWeights dw{qkv.d,conv.d,wa.d,wb.d,wz.d,norm.d,wo.d,A.d,dt.d};
    DeltaForwardScratch ht{p.h.data(),c.h.data(),a.h.data(),b.h.data(),z.h.data(),q.h.data(),k.h.data(),dec.h.data(),beta.h.data(),r.h.data(),g.h.data()};
    DeltaForwardScratch gt{p.d,c.d,a.d,b.d,z.d,q.d,k.d,dec.d,beta.d,r.d,g.d};
    for(int t=0;t<3;++t) {
        for(int i=0;i<H;++i)input.h[i]=((i+t)%7-3)*0.0625f;
        input.upload();
        delta_forward_reference(s,hw,ht,input.h.data(),hist.h.data(),state.h.data(),out.h.data(),1e-6f);
        delta_forward(s,dw,gt,input.d,hist.d,state.d,out.d,1e-6f,nullptr);
        check(cudaDeviceSynchronize());hist.compare();state.compare();out.compare();
    }
}
int main(){
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||count==0)return 77;
    for(int i=0;i<count;++i){check(cudaSetDevice(i));run({17,{1,2,7,13}});run({2048,{16,32,128,128}});
        std::printf("GPU %d: DeltaNet forward passed\n",i);}
}
