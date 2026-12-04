#include "delta_components.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qwen4 {
namespace {
constexpr int threads=256;
__device__ float widen(uint16_t x) {
    return __uint_as_float(static_cast<unsigned int>(x)<<16);
}
__device__ float sigmoid(float x) {
    const float e=expf(-fabsf(x));
    return x>=0.f?1.f/(1.f+e):e/(1.f+e);
}
__device__ float sum(float x,float* shared) {
    const int t=threadIdx.x;
    shared[t]=x;
    __syncthreads();
    for(int s=threads/2;s;s/=2) {
        if(t<s) shared[t]+=shared[t+s];
        __syncthreads();
    }
    return shared[0];
}
__global__ void projection_kernel(const uint16_t* w,const float* x,float* y,int cols) {
    const size_t base=static_cast<size_t>(blockIdx.x)*cols;
    float acc=0.f;
    for(int j=threadIdx.x;j<cols;j+=threads) acc=fmaf(widen(w[base+j]),x[j],acc);
    __shared__ float tmp[threads];
    acc=sum(acc,tmp);
    if(threadIdx.x==0) y[blockIdx.x]=acc;
}
__global__ void conv_kernel(const uint16_t* w,const float* x,float* hist,float* y,int ch) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=ch) return;
    float a=0.f;
    for(int j=0;j<3;++j) a=fmaf(widen(w[4*c+j]),hist[j*ch+c],a);
    a=fmaf(widen(w[4*c+3]),x[c],a);
    y[c]=a*sigmoid(a);
    hist[c]=hist[ch+c]; hist[ch+c]=hist[2*ch+c]; hist[2*ch+c]=x[c];
}
__global__ void qk_kernel(const float* q,const float* k,float* qo,float* ko,int dim,float eps) {
    const size_t base=static_cast<size_t>(blockIdx.x)*dim;
    float qq=0.f,kk=0.f;
    for(int j=threadIdx.x;j<dim;j+=threads) {
        const float a=q[base+j],b=k[base+j];
        qq=fmaf(a,a,qq); kk=fmaf(b,b,kk);
    }
    __shared__ float qr[threads],kr[threads];
    const float qs=rsqrtf(sum(qq,qr)+eps)*rsqrtf(static_cast<float>(dim));
    const float ks=rsqrtf(sum(kk,kr)+eps);
    for(int j=threadIdx.x;j<dim;j+=threads) {
        qo[base+j]=q[base+j]*qs; ko[base+j]=k[base+j]*ks;
    }
}
__global__ void gates_kernel(const float* a,const float* b,const float* A,const float* dt,
                             float* decay,float* beta,int heads) {
    const int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=heads) return;
    const float x=a[h]+dt[h];
    decay[h]=expf(A[h]*(fmaxf(x,0.f)+log1pf(expf(-fabsf(x)))));
    beta[h]=sigmoid(b[h]);
}
void check(const char* name) {
    const auto s=cudaGetLastError();
    if(s!=cudaSuccess) throw std::runtime_error(std::string(name)+": "+cudaGetErrorString(s));
}
void require(bool ok) {
    if(!ok) throw std::invalid_argument("invalid DeltaNet component arguments");
}
}
void delta_projection(const uint16_t* w,const float* x,float* y,int rows,int cols,cudaStream_t stream) {
    require(w&&x&&y&&x!=y&&rows>0&&cols>0&&cols<=65536);
    projection_kernel<<<rows,threads,0,stream>>>(w,x,y,cols);
    check("DeltaNet projection");
}
void delta_conv(const uint16_t* w,const float* x,float* history,float* y,int channels,cudaStream_t stream) {
    require(w&&x&&history&&y&&x!=history&&x!=y&&history!=y&&channels>0&&channels<=65536);
    conv_kernel<<<(channels+threads-1)/threads,threads,0,stream>>>(w,x,history,y,channels);
    check("DeltaNet convolution");
}
void delta_qk(const float* q,const float* k,float* qo,float* ko,int heads,int dim,float eps,cudaStream_t stream) {
    require(q&&k&&qo&&ko&&qo!=ko&&qo!=q&&qo!=k&&ko!=q&&ko!=k&&heads>0&&dim>0&&dim<=65536&&std::isfinite(eps)&&eps>0);
    qk_kernel<<<heads,threads,0,stream>>>(q,k,qo,ko,dim,eps);
    check("DeltaNet QK normalization");
}
void delta_gates(const float* a,const float* b,const float* A,const float* dt,float* decay,float* beta,int heads,cudaStream_t stream) {
    require(a&&b&&A&&dt&&decay&&beta&&decay!=beta&&heads>0&&heads<=65536);
    gates_kernel<<<(heads+threads-1)/threads,threads,0,stream>>>(a,b,A,dt,decay,beta,heads);
    check("DeltaNet gates");
}
} // namespace qwen4
