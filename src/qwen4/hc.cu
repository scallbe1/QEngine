#include "hc.h"
#include "delta_components.h"
#include <cuda_runtime.h>
#include <string>
namespace qwen4 {
namespace {
constexpr int threads=256;
__device__ float widen(uint16_t x){return __uint_as_float(static_cast<unsigned>(x)<<16);}
__device__ float rounded(float x){
    unsigned u=__float_as_uint(x);
    return widen(static_cast<uint16_t>((u&0x7fffffffU)>0x7f800000U?
        (u>>16)|0x40U:(u+0x7fffU+((u>>16)&1U))>>16));
}
__device__ float sigmoid(float x){
    const float e=expf(-fabsf(x));return x>=0.f?1.f/(1.f+e):e/(1.f+e);
}
__global__ void norm_kernel(HcShape s,const float* r,NativeParam w,float* n){
    const int base=blockIdx.x*s.hidden,t=threadIdx.x;
    float ss=0;
    for(int j=t;j<s.hidden;j+=threads){const float x=r[base+j];ss=fmaf(x,x,ss);}
    __shared__ float red[threads];
    red[t]=ss;__syncthreads();
    for(int stride=threads/2;stride;stride/=2){
        if(t<stride)red[t]+=red[t+stride];__syncthreads();
    }
    const float scale=rsqrtf(red[0]/s.hidden+s.epsilon);
    for(int j=t;j<s.hidden;j+=threads){
        const float x=r[base+j]*scale*(s.norm_offset+w[base+j]);
        n[base+j]=s.round_activations?rounded(x):x;
    }
}
__global__ void mid_kernel(HcShape s,const float* down,float* latent,float* injection,bool inject){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<s.rank){const float x=down[i]/s.branches;const float y=x*sigmoid(x);latent[i]=s.round_activations?rounded(y):y;}
    if(inject&&i<s.branches)injection[i]=2.f*sigmoid(down[s.rank+i]/s.branches);
}
__global__ void mix_kernel(HcShape s,const float* normalized,const float* gates,float* mixed){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=s.hidden)return;
    float sum=0;
    for(int b=0;b<s.branches;++b){
        const int i=b*s.hidden+j;sum+=sigmoid(gates[i])*normalized[i];
    }
    const float x=sum/s.branches;mixed[j]=s.round_activations?rounded(x):x;
}
__global__ void write_kernel(HcShape s,float* r,const float* inj,const float* out){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<s.hidden)for(int b=0;b<s.branches;++b){
        const int i=b*s.hidden+j;r[i]=fmaf(inj[b],out[j],r[i]);
    }
}
void check(const char* op){
    const auto e=cudaGetLastError();
    if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
}
void hc_read(HcShape s,HcWeights w,HcScratch t,const float* residual,
             float* mixed,float* injection,cudaStream_t stream,bool inject){
    validate_hc(s,w,t,residual,mixed,injection,inject);
    norm_kernel<<<s.branches,threads,0,stream>>>(s,residual,w.norm,t.normalized);check("HC norm");
    delta_projection(w.down,t.normalized,t.down,s.rank+(inject?s.branches:0),s.width(),stream);
    const int count=s.rank>s.branches?s.rank:s.branches;
    mid_kernel<<<(count+threads-1)/threads,threads,0,stream>>>(s,t.down,t.latent,injection,inject);check("HC mid");
    delta_projection(w.up,t.latent,t.gates,s.width(),s.rank,stream);
    mix_kernel<<<(s.hidden+threads-1)/threads,threads,0,stream>>>(s,t.normalized,t.gates,mixed);check("HC mix");
}
void hc_write(HcShape s,float* residual,const float* injection,const float* output,cudaStream_t stream){
    s.validate();
    if(!residual||!injection||!output||residual==output||residual==injection||output==injection)
        throw std::invalid_argument("invalid hyper-connection write buffers");
    write_kernel<<<(s.hidden+threads-1)/threads,threads,0,stream>>>(s,residual,injection,output);check("HC write");
}
}
