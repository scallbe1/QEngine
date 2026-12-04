#include "../src/qwen4/kv_cache.h"
#include "../src/qwen4/cuda_backend.h"
#include "../src/qwen4/selected_attention.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <array>
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<typename T>struct Buffer{
    T* d=nullptr;
    explicit Buffer(size_t n){check(cudaMalloc(reinterpret_cast<void**>(&d),n*sizeof(T)));}
    ~Buffer(){cudaFree(d);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void upload(const T* p,size_t n){check(cudaMemcpy(d,p,n*sizeof(T),cudaMemcpyHostToDevice));}
};
static void run(int device,qwen4::Kv16 format){
    using namespace qwen4;
    CudaBackend backend;
    KvCache c(backend,device,{1,8,1,2,format},64);
    const uint16_t one=format==Kv16::fp16?0x3c00:0x3f80;
    const uint16_t two=0x4000;
    const uint16_t k[]={one,0},v[]={two,one},v2[]={0,two};
    c.append_host(0,0,format,k,v,2);
    Buffer<uint16_t> dk(2),dv(2);
    dk.upload(k,2);dv.upload(v2,2);
    c.append_device(0,1,format,dk.d,dv.d,2);
    auto view=c.view(0);
    std::array<uint16_t,4> raw{};
    check(cudaMemcpy(raw.data(),view.values,8,cudaMemcpyDeviceToHost));
    if(raw!=std::array<uint16_t,4>{two,one,0,two}||view.committed_rows!=2)
        throw std::runtime_error("KV append mismatch");
    Buffer<float> q(2),scratch(2),out(2);
    Buffer<int> ids(2);const float query[]={1,0};const int rows[]={0,1};
    q.upload(query,2);ids.upload(rows,2);
    selected_attention({1,1,2,view.committed_rows,2,1},view.format,q.d,view.keys,view.values,
                       ids.d,scratch.d,out.d,1.f,nullptr);
    check(cudaDeviceSynchronize());
    float result[2]{};
    check(cudaMemcpy(result,out.d,sizeof(result),cudaMemcpyDeviceToHost));
    if(std::fabs(result[0]-1.f)>1e-6f||std::fabs(result[1]-1.5f)>1e-6f)
        throw std::runtime_error("cache attention mismatch");
    c.truncate_all(1);
    c.append_host(0,1,format,k,v,2);
    view=c.view(0);
    check(cudaMemcpy(raw.data(),view.values,8,cudaMemcpyDeviceToHost));
    if(raw!=std::array<uint16_t,4>{two,one,two,one})throw std::runtime_error("KV rollback mismatch");
}
int main(){
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    for(int i=0;i<count;++i){check(cudaSetDevice(i));run(i,qwen4::Kv16::fp16);run(i,qwen4::Kv16::bf16);
        std::printf("GPU %d: KV cache smoke passed\n",i);}
}
