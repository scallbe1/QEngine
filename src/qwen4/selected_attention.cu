#include "selected_attention.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <string>

namespace qwen4 {
namespace {
constexpr int threads=128;
__device__ float widen(uint16_t x,Kv16 format) {
    return format==Kv16::bf16?__uint_as_float(static_cast<unsigned int>(x)<<16):
                              __half2float(__ushort_as_half(x));
}
__global__ void score_kernel(AttentionShape s,Kv16 format,const float* q,
                              const uint16_t* k,const int* ids,float* scores,float scale) {
    const int h=blockIdx.y,j=blockIdx.x,t=threadIdx.x;
    const size_t at=static_cast<size_t>(h)*s.selected+j;
    const int row=ids[at];
    if(row<0||row>s.position||(j&&row<=ids[at-1])) {
        if(t==0) scores[at]=CUDART_NAN_F;
        return;
    }
    const int kh=h/(s.query_heads/s.kv_heads);
    const size_t base=(static_cast<size_t>(row)*s.kv_heads+kh)*s.dim;
    const float* qh=q+static_cast<size_t>(h)*s.dim;
    float dot=0.f;
    for(int d=t;d<s.dim;d+=threads) dot=fmaf(qh[d],widen(k[base+d],format),dot);
    __shared__ float red[threads];
    red[t]=dot;__syncthreads();
    for(int stride=threads/2;stride;stride/=2) {
        if(t<stride)red[t]+=red[t+stride];
        __syncthreads();
    }
    if(t==0)scores[at]=red[0]*scale;
}
__global__ void output_kernel(AttentionShape s,Kv16 format,const uint16_t* v,
                               const int* ids,float* scores,float* output) {
    const int h=blockIdx.x,t=threadIdx.x,kh=h/(s.query_heads/s.kv_heads);
    const size_t off=static_cast<size_t>(h)*s.selected;
    float* p=scores+off;
    __shared__ int valid;
    if(t==0) {
        valid=1;
        float maximum=-CUDART_INF_F;
        for(int j=0;j<s.selected;++j){
            if(!isfinite(p[j]))valid=0;
            maximum=fmaxf(maximum,p[j]);
        }
        if(valid){
            float denom=0.f;
            for(int j=0;j<s.selected;++j){p[j]=expf(p[j]-maximum);denom+=p[j];}
            for(int j=0;j<s.selected;++j)p[j]/=denom;
        }
    }
    __syncthreads();
    for(int d=t;d<s.dim;d+=threads){
        float sum=0.f;
        if(valid){
            for(int j=0;j<s.selected;++j){
                const size_t base=(static_cast<size_t>(ids[off+j])*s.kv_heads+kh)*s.dim;
                sum=fmaf(p[j],widen(v[base+d],format),sum);
            }
        }else sum=CUDART_NAN_F;
        output[static_cast<size_t>(h)*s.dim+d]=sum;
    }
}
void check(const char* name){
    const auto status=cudaGetLastError();
    if(status!=cudaSuccess)throw std::runtime_error(std::string(name)+": "+cudaGetErrorString(status));
}
}
void selected_attention(AttentionShape s,Kv16 format,const float* q,
                        const uint16_t* k,const uint16_t* v,const int* ids,
                        float* scratch,float* output,float scale,cudaStream_t stream){
    s.validate();validate_format(format);
    if(!q||!k||!v||!ids||!scratch||!output||q==scratch||q==output||scratch==output||
       !std::isfinite(scale)||scale<=0)
        throw std::invalid_argument("invalid selected attention buffers");
    score_kernel<<<dim3(s.selected,s.query_heads),threads,0,stream>>>(s,format,q,k,ids,scratch,scale);
    check("selected attention scores");
    output_kernel<<<s.query_heads,threads,0,stream>>>(s,format,v,ids,scratch,output);
    check("selected attention output");
}
} // namespace qwen4
