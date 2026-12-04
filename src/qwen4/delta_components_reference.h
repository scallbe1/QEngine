#pragma once
#include "bf16_expert_reference.h"
#include "native_param.h"
#include <cmath>
#include <cstddef>

namespace qwen4 {
// Candidate Flash-Next-compatible primitives. Shapes and rounding policy
// must be checked against the actual Qwen4 checkpoint before integration.
inline float delta_sigmoid(float x) {
    const float e = std::exp(-std::fabs(x));
    return x >= 0.f ? 1.f/(1.f+e) : e/(1.f+e);
}
inline float delta_softplus(float x) {
    return std::fmax(x,0.f)+std::log1p(std::exp(-std::fabs(x)));
}
inline void delta_projection_reference(NativeParam w, const float* x,
                                       float* y, int rows, int cols) {
    for(int r=0;r<rows;++r){
        float v=0.f;
        for(int c=0;c<cols;++c)v=std::fma(w[static_cast<size_t>(r)*cols+c],x[c],v);
        y[r]=v;
    }
}
// Channel-major weights [channels,4], history [3,channels] oldest first.
inline void delta_conv_reference(NativeParam w, const float* x,
                                 float* history, float* y, int channels) {
    for (int c=0;c<channels;++c) {
        float a=0.f;
        for (int j=0;j<3;++j)
            a=std::fma(w[4*c+j],history[j*channels+c],a);
        a=std::fma(w[4*c+3],x[c],a);
        y[c]=silu(a);
        history[c]=history[channels+c];
        history[channels+c]=history[2*channels+c];
        history[2*channels+c]=x[c];
    }
}
inline void delta_qk_reference(const float* q, const float* k, float* qo,
                               float* ko, int heads, int dim, float eps) {
    for (int h=0;h<heads;++h) {
        const size_t base=static_cast<size_t>(h)*dim;
        float qq=0.f,kk=0.f;
        for(int j=0;j<dim;++j) {
            qq=std::fma(q[base+j],q[base+j],qq);
            kk=std::fma(k[base+j],k[base+j],kk);
        }
        const float qs=1.f/std::sqrt(qq+eps)/std::sqrt(static_cast<float>(dim));
        const float ks=1.f/std::sqrt(kk+eps);
        for(int j=0;j<dim;++j) {
            qo[base+j]=q[base+j]*qs; ko[base+j]=k[base+j]*ks;
        }
    }
}
// A is already transformed to a nonpositive coefficient, not raw A_log.
inline void delta_gates_reference(const float* a,const float* b,const float* A,
                                  const float* dt,float* decay,float* beta,int heads) {
    for(int h=0;h<heads;++h) {
        decay[h]=std::exp(A[h]*delta_softplus(a[h]+dt[h]));
        beta[h]=delta_sigmoid(b[h]);
    }
}
} // namespace qwen4
