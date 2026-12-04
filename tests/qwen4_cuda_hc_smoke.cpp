#include "../src/qwen4/hc.h"
#include <cuda_runtime.h>
#include <cstdio>
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<typename T>struct Buffer{
    std::vector<T> h;T* d=nullptr;
    explicit Buffer(size_t n):h(n){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));}
    ~Buffer(){cudaFree(d);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void upload(){check(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void compare(float tol){
        std::vector<T> actual(h.size());
        check(cudaMemcpy(actual.data(),d,actual.size()*sizeof(T),cudaMemcpyDeviceToHost));
        for(size_t i=0;i<actual.size();++i)
            if(!std::isfinite(actual[i])||std::fabs(actual[i]-h[i])>tol*(1+std::fabs(h[i])))
                throw std::runtime_error("HC numerical mismatch");
    }
};
static void run(qwen4::HcShape s){
    using namespace qwen4;
    Buffer<uint16_t> norm(s.width()),down(size_t(s.rank+s.branches)*s.width()),up(size_t(s.width())*s.rank);
    for(size_t i=0;i<norm.h.size();++i)norm.h[i]=bf16_round((int(i%5)-2)*0.03125f);
    for(size_t i=0;i<down.h.size();++i)down.h[i]=bf16_round((int((i+i/13)%7)-3)*0.0078125f);
    for(size_t i=0;i<up.h.size();++i)up.h[i]=bf16_round((int((i+i/17)%7)-3)*0.015625f);
    norm.upload();down.upload();up.upload();
    Buffer<float> r(s.width()),n(s.width()),d(s.rank+s.branches),l(s.rank),g(s.width()),mixed(s.hidden),inj(s.branches),out(s.hidden);
    for(size_t i=0;i<r.h.size();++i)r.h[i]=(int(i%11)-5)*0.125f;
    for(size_t i=0;i<out.h.size();++i)out.h[i]=(int(i%7)-3)*0.0625f;
    r.upload();out.upload();
    HcWeights hw{norm.h.data(),down.h.data(),up.h.data()},dw{norm.d,down.d,up.d};
    HcScratch ht{n.h.data(),d.h.data(),l.h.data(),g.h.data()},dt{n.d,d.d,l.d,g.d};
    for(int step=0;step<3;++step){
        hc_read_reference(s,hw,ht,r.h.data(),mixed.h.data(),inj.h.data());
        hc_read(s,dw,dt,r.d,mixed.d,inj.d,nullptr);
        mixed.compare(0.008f);inj.compare(0.002f);
        hc_write_reference(s,r.h.data(),inj.h.data(),out.h.data());
        hc_write(s,r.d,inj.d,out.d,nullptr);r.compare(0.002f);
    }
}
int main(){
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    for(int i=0;i<count;++i){check(cudaSetDevice(i));run({17,2,7,1e-6f,1.f});run({2048,4,256,1e-6f,1.f});
        std::printf("GPU %d: hyper-connections passed\n",i);}
}
