#include "engram_compute.h"
#include "delta_components.h"
#include <cuda_runtime.h>
#include <string>
namespace qwen4 {
namespace {
constexpr int threads=256;
__device__ float widen(uint16_t x){return __uint_as_float(static_cast<unsigned>(x)<<16);}
__device__ float sigmoid(float x){const float e=expf(-fabsf(x));return x>=0?1.f/(1.f+e):e/(1.f+e);}
__device__ float reduce(float x,float* a){
    const int t=threadIdx.x;a[t]=x;__syncthreads();
    for(int d=threads/2;d;d/=2){if(t<d)a[t]+=a[t+d];__syncthreads();}
    const float result=a[0];__syncthreads();return result;
}
__global__ void expand(const uint16_t* in,float* out,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=widen(in[i]);
}
__global__ void gating(EngramShape s,EngramWeights w,EngramScratch t,const float* r){
    const int off=blockIdx.x*s.hidden,tid=threadIdx.x;
    __shared__ float a[threads];
    float sk=0,sq=0;
    for(int j=tid;j<s.hidden;j+=threads){
        const int i=off+j;sk=fmaf(t.key[i],t.key[i],sk);sq=fmaf(r[i],r[i],sq);
    }
    const float ik=rsqrtf(reduce(sk,a)/s.hidden+s.epsilon);
    const float iq=rsqrtf(reduce(sq,a)/s.hidden+s.epsilon);
    float dot=0;
    for(int j=tid;j<s.hidden;j+=threads){
        const int i=off+j;
        dot+=t.key[i]*ik*(s.norm_offset+w.key_norm[i])*r[i]*iq*(s.norm_offset+w.query_norm[i]);
    }
    dot=reduce(dot,a)*rsqrtf(static_cast<float>(s.hidden));
    const float gate=sigmoid(s.zero_dot_is_zero&&dot==0.f?0.f:copysignf(sqrtf(fmaxf(fabsf(dot),1e-6f)),dot));
    float ss=0;
    for(int j=tid;j<s.hidden;j+=threads){
        const float x=gate*t.value[j];t.gated[off+j]=x;ss=fmaf(x,x,ss);
    }
    const float ic=rsqrtf(reduce(ss,a)/s.hidden+s.epsilon);
    for(int j=tid;j<s.hidden;j+=threads){
        const int i=off+j;t.normalized[i]=t.gated[i]*ic*(s.norm_offset+w.conv_norm[i]);
    }
}
__global__ void convolution(EngramShape s,EngramWeights w,EngramScratch t,float* r,float* hist){
    const int width=s.hidden*s.branches,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
    float y=0;
    for(int j=0;j<s.taps-1;++j)y=fmaf(widen(w.conv[i*s.taps+j]),hist[j*s.dilation*width+i],y);
    y=fmaf(widen(w.conv[i*s.taps+s.taps-1]),t.normalized[i],y);
    r[i]+=t.gated[i]+y*sigmoid(y);
    const int rows=(s.taps-1)*s.dilation;
    for(int j=0;j<rows-1;++j)hist[j*width+i]=hist[(j+1)*width+i];
    hist[(rows-1)*width+i]=t.normalized[i];
}
void check(cudaError_t e,const char* op){if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));}
}
void engram_apply(EngramShape s,EngramWeights w,EngramScratch t,const uint16_t* embedding,
                  float* residual,float* history,cudaStream_t stream){
    validate_engram(s,w,t,residual,history);
    if(!embedding)throw std::invalid_argument("missing Engram embedding");
    expand<<<(s.embedding+255)/256,256,0,stream>>>(embedding,t.embedding,s.embedding);
    check(cudaGetLastError(),"Engram widen");
    delta_projection(w.key,t.embedding,t.key,s.width(),s.embedding,stream);
    delta_projection(w.value,t.embedding,t.value,s.hidden,s.embedding,stream);
    gating<<<s.branches,threads,0,stream>>>(s,w,t,residual);check(cudaGetLastError(),"Engram gates");
    convolution<<<(s.width()+255)/256,256,0,stream>>>(s,w,t,residual,history);
    check(cudaGetLastError(),"Engram convolution");
}
void engram_gather_apply(const EngramTable& table,const std::vector<uint64_t>& ids,
                         EngramShape s,EngramWeights w,EngramScratch t,uint16_t* embedding,
                         float* residual,float* history,cudaStream_t stream){
    validate_engram(s,w,t,residual,history);
    if(!embedding||!table.width()||ids.size()!=static_cast<size_t>(s.embedding)/table.width()||
       static_cast<size_t>(s.embedding)%table.width())
        throw std::invalid_argument("Engram gathered embedding width mismatch");
    std::vector<uint16_t> host(s.embedding);
    table.gather(ids,host.data(),host.size());
    check(cudaMemcpyAsync(embedding,host.data(),host.size()*sizeof(uint16_t),cudaMemcpyHostToDevice,stream),"Engram staging");
    check(cudaStreamSynchronize(stream),"Engram staging completion");
    engram_apply(s,w,t,embedding,residual,history,stream);
}
}
