#include "../src/qwen4/selected_attention.h"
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
static void run(qwen4::AttentionShape s,qwen4::Kv16 fmt){
    using namespace qwen4;
    const size_t cache=static_cast<size_t>(s.rows)*s.kv_heads*s.dim;
    const size_t n=static_cast<size_t>(s.query_heads)*s.selected;
    Buffer<uint16_t> k(cache),v(cache);Buffer<int> ids(n);
    Buffer<float> q(static_cast<size_t>(s.query_heads)*s.dim),out(q.h.size()),scratch(n);
    const uint16_t fp[]={0x3000,0xb000,0x3400,0xb400,0};
    const uint16_t bf[]={0x3e00,0xbe00,0x3e80,0xbe80,0};
    const uint16_t* p=fmt==Kv16::fp16?fp:bf;
    for(size_t i=0;i<cache;++i){k.h[i]=p[(i+i/13)%5];v.h[i]=p[(i*3+i/17)%5];}
    for(size_t i=0;i<q.h.size();++i)q.h[i]=(static_cast<int>(i%11)-5)*0.25f;
    for(int h=0;h<s.query_heads;++h)
        for(int j=0;j<s.selected;++j)ids.h[static_cast<size_t>(h)*s.selected+j]=j*2+(h%2);
    k.upload();v.upload();q.upload();ids.upload();
    std::vector<float> expected(q.h.size());
    const float scale=1.f/std::sqrt(static_cast<float>(s.dim));
    selected_attention_reference(s,fmt,q.h.data(),k.h.data(),v.h.data(),ids.h.data(),expected.data(),scale);
    selected_attention(s,fmt,q.d,k.d,v.d,ids.d,scratch.d,out.d,scale,nullptr);
    check(cudaDeviceSynchronize());out.download();
    for(size_t i=0;i<out.h.size();++i)
        if(!std::isfinite(out.h[i])||std::fabs(out.h[i]-expected[i])>1e-4f+1e-4f*std::fabs(expected[i]))
            throw std::runtime_error("selected attention mismatch");
    ids.h[0]=s.rows;ids.upload();
    selected_attention(s,fmt,q.d,k.d,v.d,ids.d,scratch.d,out.d,scale,nullptr);
    check(cudaDeviceSynchronize());out.download();
    for(int j=0;j<s.dim;++j)if(!std::isnan(out.h[j]))throw std::runtime_error("invalid row not rejected");
    for(size_t j=s.dim;j<out.h.size();++j)if(!std::isfinite(out.h[j]))throw std::runtime_error("valid head corrupted");
}
int main(){
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||count==0)return 77;
    for(int i=0;i<count;++i){
        check(cudaSetDevice(i));
        run({2,1,7,19,5,15},qwen4::Kv16::fp16);
        run({16,2,256,4096,2048,4095},qwen4::Kv16::bf16);
        std::printf("GPU %d: selected attention smoke passed\n",i);
    }
}
