#include "delta_forward.h"
#include "delta_components.h"
#include "delta_step.h"
#include <cuda_runtime.h>
#include <string>

namespace qwen4 {
namespace {
constexpr int threads=256;
__global__ void output_kernel(const float* rec,const float* z,const uint16_t* norm,
                              float* gated,int dim,float eps) {
    const size_t base=static_cast<size_t>(blockIdx.x)*dim;
    float ss=0.f;
    for(int j=threadIdx.x;j<dim;j+=threads) {
        const float x=rec[base+j]; ss=fmaf(x,x,ss);
    }
    __shared__ float red[threads];
    red[threadIdx.x]=ss;
    __syncthreads();
    for(int stride=threads/2;stride;stride/=2) {
        if(threadIdx.x<stride) red[threadIdx.x]+=red[threadIdx.x+stride];
        __syncthreads();
    }
    const float scale=rsqrtf(red[0]/dim+eps);
    for(int j=threadIdx.x;j<dim;j+=threads) {
        const float x=z[base+j], e=expf(-fabsf(x));
        const float gate=x>=0.f?1.f/(1.f+e):e/(1.f+e);
        const float weight=__uint_as_float(static_cast<unsigned int>(norm[j])<<16);
        gated[base+j]=rec[base+j]*scale*weight*gate;
    }
}
}
void delta_forward(DeltaForwardShape s,DeltaForwardWeights w,DeltaForwardScratch t,
                   const float* input,float* history,float* state,float* output,
                   float eps,cudaStream_t stream) {
    validate_delta_forward(s,w,t,input,history,state,output,eps);
    const int heads=s.recurrent.value_heads;
    delta_projection(w.qkv,input,t.proj,s.channels(),s.hidden,stream);
    delta_projection(w.a,input,t.a,heads,s.hidden,stream);
    delta_projection(w.b,input,t.b,heads,s.hidden,stream);
    delta_projection(w.z,input,t.z,s.v(),s.hidden,stream);
    delta_conv(w.conv,t.proj,history,t.conv,s.channels(),stream);
    delta_qk(t.conv,t.conv+s.qk(),t.q,t.k,s.recurrent.key_heads,s.recurrent.key_dim,eps,stream);
    delta_gates(t.a,t.b,w.A,w.dt,t.decay,t.beta,heads,stream);
    delta_step(s.recurrent,t.q,t.k,t.conv+2*s.qk(),t.decay,t.beta,state,t.rec,stream);
    output_kernel<<<heads,threads,0,stream>>>(t.rec,t.z,w.norm,t.gated,s.recurrent.value_dim,eps);
    const auto status=cudaGetLastError();
    if(status!=cudaSuccess) throw std::runtime_error(std::string("DeltaNet output: ")+cudaGetErrorString(status));
    delta_projection(w.out,t.gated,output,s.hidden,s.v(),stream);
}
} // namespace qwen4
