#include "rope_index.h"
#include <cuda_runtime.h>
#include <string>

namespace qwen4 {
namespace {
__device__ float widen(uint16_t x){return __uint_as_float(static_cast<unsigned int>(x)<<16);}
__device__ uint16_t narrow(float x){
    unsigned int u=__float_as_uint(x);
    if((u&0x7fffffffU)>0x7f800000U)return static_cast<uint16_t>((u>>16)|0x40U);
    return static_cast<uint16_t>((u+0x7fffU+((u>>16)&1U))>>16);
}
__device__ float rotate(RopeSpec s,const float* x,int i){
    if(i>=s.rotary)return x[i];
    const int half=s.rotary/2,j=i%half;
    const double a=s.position*pow(s.theta,-2.0*j/s.rotary);
    double sn,cs;sincos(a,&sn,&cs);
    return static_cast<float>(i<half?x[j]*cs-x[j+half]*sn:x[j]*sn+x[j+half]*cs);
}
__global__ void rope_kernel(RopeSpec s,const float* x,float* y){
    for(int i=threadIdx.x;i<s.dim;i+=blockDim.x)y[i]=rotate(s,x,i);
}
template<bool pooled> __global__ void prep_kernel(RopeSpec s,const float* q,
       const uint16_t* raw,const uint16_t* w,float* out,uint16_t* key,int rows,float eps,float offset){
    extern __shared__ float x[];
    __shared__ float red[256];
    const int t=threadIdx.x;
    float ss=0;
    for(int i=t;i<s.dim;i+=256){
        float a=0;
        if(pooled){
            for(int r=0;r<rows;++r)a+=widen(raw[r*s.dim+i]);
            a=widen(narrow(a/rows));
        }else a=q[i];
        x[i]=a;ss=fmaf(a,a,ss);
    }
    red[t]=ss;__syncthreads();
    for(int stride=128;stride;stride/=2){
        if(t<stride)red[t]+=red[t+stride];
        __syncthreads();
    }
    const float scale=rsqrtf(red[0]/s.dim+eps);
    for(int i=t;i<s.dim;i+=256)x[i]=x[i]*scale*(offset+widen(w[i]));
    __syncthreads();
    for(int i=t;i<s.dim;i+=256){
        const float a=rotate(s,x,i);
        if(pooled)key[i]=narrow(a);else out[i]=a;
    }
}
void check(const char* name){
    const auto s=cudaGetLastError();
    if(s!=cudaSuccess)throw std::runtime_error(std::string(name)+": "+cudaGetErrorString(s));
}
}
void rope_apply(RopeSpec s,const float* x,float* y,cudaStream_t stream){
    s.validate();if(!x||!y||x==y)throw std::invalid_argument("invalid RoPE buffers");
    rope_kernel<<<1,256,0,stream>>>(s,x,y);check("native RoPE");
}
void index_query_prepare(RopeSpec s,const float* x,const uint16_t* w,float* y,
                         float eps,float offset,cudaStream_t stream){
    validate_index_prep(s,eps,offset);
    if(!x||!w||!y||x==y)throw std::invalid_argument("invalid index query buffers");
    prep_kernel<false><<<1,256,s.dim*sizeof(float),stream>>>(s,x,nullptr,w,y,nullptr,0,eps,offset);
    check("index query preparation");
}
void index_key_prepare(RopeSpec s,const uint16_t* raw,const uint16_t* w,uint16_t* y,
                       int block_rows,float eps,float offset,cudaStream_t stream){
    validate_index_prep(s,eps,offset);
    if(!raw||!w||!y||raw==y||w==y||block_rows<=0||block_rows>256||
       s.position%block_rows||s.position+block_rows>1048576)
        throw std::invalid_argument("invalid pooled index key arguments");
    prep_kernel<true><<<1,256,s.dim*sizeof(float),stream>>>(s,nullptr,raw,w,nullptr,y,block_rows,eps,offset);
    check("pooled index key preparation");
}
}
