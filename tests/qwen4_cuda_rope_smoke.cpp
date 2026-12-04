#include "../src/qwen4/rope_index.h"
#include <cuda_runtime.h>
#include <cstdio>
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<typename T>struct Buffer{
    std::vector<T> h;T* d=nullptr;
    explicit Buffer(size_t n):h(n){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));}
    ~Buffer(){cudaFree(d);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void upload(){check(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void download(){check(cudaMemcpy(h.data(),d,h.size()*sizeof(T),cudaMemcpyDeviceToHost));}
};
static void run(int dim,int rot,int pos){
    using namespace qwen4;
    RopeSpec s{dim,rot,pos,1e7};
    Buffer<float> x(dim),out(dim);
    Buffer<uint16_t> w(dim),raw(dim*4),key(dim);
    for(int i=0;i<dim;++i){
        x.h[i]=(i%11-5)*0.125f;w.h[i]=bf16_round((i%3-1)*0.125f);
        for(int r=0;r<4;++r)raw.h[r*dim+i]=bf16_round(((i+r)%7-3)*0.125f);
    }
    x.upload();w.upload();raw.upload();
    std::vector<float> expected(dim);std::vector<uint16_t> ek(dim);
    auto compare=[&](){
        out.download();
        for(int i=0;i<dim;++i)
            if(!std::isfinite(out.h[i])||std::fabs(out.h[i]-expected[i])>2e-5f)
                throw std::runtime_error("RoPE/index query mismatch");
    };
    rope_reference(s,x.h.data(),expected.data());rope_apply(s,x.d,out.d,nullptr);compare();
    index_query_reference(s,x.h.data(),w.h.data(),expected.data(),1e-6f,1.f);
    index_query_prepare(s,x.d,w.d,out.d,1e-6f,1.f,nullptr);compare();
    s.position-=s.position%4;
    index_key_reference(s,raw.h.data(),w.h.data(),ek.data(),4,1e-6f,1.f);
    index_key_prepare(s,raw.d,w.d,key.d,4,1e-6f,1.f,nullptr);key.download();
    for(int i=0;i<dim;++i){
        const float a=bf16_to_float(key.h[i]),b=bf16_to_float(ek[i]);
        if(!std::isfinite(a)||std::fabs(a-b)>0.0001f+0.008f*std::fabs(b))
            throw std::runtime_error("pooled index key mismatch");
    }
}
int main(){
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    for(int i=0;i<count;++i){check(cudaSetDevice(i));run(128,64,1048575);run(256,64,0);
        std::printf("GPU %d: RoPE/index prep passed\n",i);}
}
