#include "sparse_index.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <string>

namespace qwen4 {
namespace {
__global__ void scores_kernel(IndexShape s,const float* q,const uint16_t* keys,float* scores,int n) {
    const int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=n)return;
    const size_t base=static_cast<size_t>(b)*s.dim;
    float score=0.f;
    for(int h=0;h<s.heads;++h){
        float dot=0.f;
        const size_t qbase=static_cast<size_t>(h)*s.dim;
        for(int d=0;d<s.dim;++d){
            const float k=__uint_as_float(static_cast<unsigned int>(keys[base+d])<<16);
            dot=fmaf(q[qbase+d],k,dot);
        }
        if(!isfinite(dot)){scores[b]=CUDART_NAN_F;return;}
        score+=fmaxf(dot,0.f);
    }
    scores[b]=score*rsqrtf(static_cast<float>(s.dim));
}
}
void index_scores(IndexShape s,const float* q,const uint16_t* keys,float* scores,cudaStream_t stream){
    s.validate();
    const int n=s.complete_blocks();
    if(!q||(n&&(!keys||!scores||q==scores)))
        throw std::invalid_argument("invalid sparse index buffers");
    if(!n)return;
    scores_kernel<<<(n+127)/128,128,0,stream>>>(s,q,keys,scores,n);
    const auto status=cudaGetLastError();
    if(status!=cudaSuccess)throw std::runtime_error(std::string("index scores: ")+cudaGetErrorString(status));
}
} // namespace qwen4
