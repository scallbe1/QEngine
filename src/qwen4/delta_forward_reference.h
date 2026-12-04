#pragma once
#include "delta_step_reference.h"
#include "delta_components_reference.h"
#include <limits>

namespace qwen4 {
// Candidate single-token mixer layout, not checkpoint tensor bindings.
struct DeltaForwardShape {
    int hidden;
    DeltaShape recurrent;
    int qk() const { return recurrent.key_heads * recurrent.key_dim; }
    int v() const { return recurrent.value_heads * recurrent.value_dim; }
    int channels() const { return 2*qk()+v(); }
    void validate() const {
        recurrent.validate();
        if(hidden<=0 || hidden>65536 || channels()>65536)
            throw std::invalid_argument("unsupported DeltaNet forward shape");
    }
};
struct DeltaForwardWeights {
    const uint16_t *qkv;
    NativeParam conv;
    const uint16_t *a,*b,*z;
    NativeParam norm;
    const uint16_t *out;
    const float *A, *dt; // A is already transformed, nonpositive
};
struct DeltaForwardScratch {
    float *proj, *conv, *a, *b, *z, *q, *k, *decay, *beta, *rec, *gated;
};
inline void validate_delta_forward(DeltaForwardShape s, DeltaForwardWeights w,
                                   DeltaForwardScratch t, const float* input,
                                   float* history,float* state,float* output,float eps) {
    s.validate();
    if(!w.qkv||!w.conv||!w.a||!w.b||!w.z||!w.norm||!w.out||!w.A||!w.dt||
       !t.proj||!t.conv||!t.a||!t.b||!t.z||!t.q||!t.k||!t.decay||!t.beta||
       !t.rec||!t.gated||!input||!history||!state||!output||!std::isfinite(eps)||eps<=0)
        throw std::invalid_argument("invalid DeltaNet forward buffers or epsilon");
    const float* buffers[]={input,history,state,output,t.proj,t.conv,t.a,t.b,t.z,
                            t.q,t.k,t.decay,t.beta,t.rec,t.gated};
    for(size_t i=0;i<sizeof(buffers)/sizeof(buffers[0]);++i)
        for(size_t j=0;j<i;++j)
            if(buffers[i]==buffers[j])
                throw std::invalid_argument("aliased DeltaNet forward buffers");
}
// Shared per-head norm weight [value_dim]. FP32 normalized activation;
// sigmoid output gate follows upstream Flash-Next (rounding differs).
inline void delta_output_reference(const float* rec,const float* z,NativeParam w,
                                    float* gated,int heads,int dim,float eps) {
    for(int h=0;h<heads;++h) {
        const size_t base=static_cast<size_t>(h)*dim;
        float ss=0.f;
        for(int j=0;j<dim;++j) ss=std::fma(rec[base+j],rec[base+j],ss);
        const float scale=1.f/std::sqrt(ss/dim+eps);
        for(int j=0;j<dim;++j)
            gated[base+j]=rec[base+j]*scale*w[j]*delta_sigmoid(z[base+j]);
    }
}
inline void delta_forward_reference(DeltaForwardShape s,DeltaForwardWeights w,
                                    DeltaForwardScratch t,const float* input,float* history,
                                    float* state,float* output,float eps) {
    validate_delta_forward(s,w,t,input,history,state,output,eps);
    const int heads=s.recurrent.value_heads;
    delta_projection_reference(w.qkv,input,t.proj,s.channels(),s.hidden);
    delta_projection_reference(w.a,input,t.a,heads,s.hidden);
    delta_projection_reference(w.b,input,t.b,heads,s.hidden);
    delta_projection_reference(w.z,input,t.z,s.v(),s.hidden);
    delta_conv_reference(w.conv,t.proj,history,t.conv,s.channels());
    delta_qk_reference(t.conv,t.conv+s.qk(),t.q,t.k,s.recurrent.key_heads,s.recurrent.key_dim,eps);
    delta_gates_reference(t.a,t.b,w.A,w.dt,t.decay,t.beta,heads);
    delta_step_reference(s.recurrent,t.q,t.k,t.conv+2*s.qk(),t.decay,t.beta,state,t.rec);
    delta_output_reference(t.rec,t.z,w.norm,t.gated,heads,s.recurrent.value_dim,eps);
    delta_projection_reference(w.out,t.gated,output,s.hidden,s.v());
}
} // namespace qwen4
