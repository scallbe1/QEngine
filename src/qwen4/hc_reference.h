#pragma once
#include "rope_index_reference.h"
#include "delta_components_reference.h"

namespace qwen4 {
struct HcShape {
    int hidden, branches, rank;
    float epsilon, norm_offset;
    bool round_activations=true;
    int width() const {return hidden*branches;}
    void validate() const {
        if(hidden<=0||hidden>8192||branches<=0||branches>8||
           rank<=0||rank>4096||!std::isfinite(epsilon)||epsilon<=0||
           !std::isfinite(norm_offset))
            throw std::invalid_argument("invalid hyper-connection shape");
    }
};
// Candidate upstream Flash-Next layout; no padding, bias or quantized weights.
struct HcWeights {
    NativeParam norm; // [branches,hidden]
    const uint16_t* down; // [rank+branches,branches*hidden]
    const uint16_t* up;   // [branches*hidden,rank]
};
struct HcScratch {
    float *normalized,*down,*latent,*gates;
};
inline void validate_hc(HcShape s,HcWeights w,HcScratch t,const float* residual,
                        float* mixed,float* injection,bool inject=true){
    s.validate();
    if(!w.norm||!w.down||!w.up||!t.normalized||!t.down||!t.latent||!t.gates||
       !residual||!mixed||(inject&&!injection))
        throw std::invalid_argument("missing hyper-connection buffers");
    const float* pointers[]={residual,t.normalized,t.down,t.latent,t.gates,mixed,injection};
    for(size_t i=0;i<7;++i)for(size_t j=0;j<i;++j)
        if(pointers[i]&&pointers[i]==pointers[j])throw std::invalid_argument("aliased hyper-connection buffers");
}
// FP32 residual and injection; explicit BF16 activation rounding at
// normalized input, bottleneck and mixed output boundaries.
inline void hc_read_reference(HcShape s,HcWeights w,HcScratch t,const float* residual,
                              float* mixed,float* injection,bool inject=true){
    validate_hc(s,w,t,residual,mixed,injection,inject);
    for(int b=0;b<s.branches;++b){
        const int start=b*s.hidden;
        index_norm_reference(residual+start,w.norm+start,t.normalized+start,
                             s.hidden,s.epsilon,s.norm_offset);
        if(s.round_activations)for(int j=0;j<s.hidden;++j){
            auto& x=t.normalized[start+j];x=bf16_to_float(bf16_round(x));
        }
    }
    delta_projection_reference(w.down,t.normalized,t.down,s.rank+(inject?s.branches:0),s.width());
    for(int j=0;j<s.rank;++j){
        const float x=silu(t.down[j]/s.branches);
        t.latent[j]=s.round_activations?bf16_to_float(bf16_round(x)):x;
    }
    if(inject)for(int b=0;b<s.branches;++b)injection[b]=2.f*delta_sigmoid(t.down[s.rank+b]/s.branches);
    delta_projection_reference(w.up,t.latent,t.gates,s.width(),s.rank);
    for(int j=0;j<s.hidden;++j){
        float sum=0.f;
        for(int b=0;b<s.branches;++b){
            const int i=b*s.hidden+j;
            sum+=delta_sigmoid(t.gates[i])*t.normalized[i];
        }
        const float x=sum/s.branches;
        mixed[j]=s.round_activations?bf16_to_float(bf16_round(x)):x;
    }
}
inline void hc_write_reference(HcShape s,float* residual,const float* injection,const float* output){
    s.validate();
    if(!residual||!injection||!output||residual==output||residual==injection||output==injection)
        throw std::invalid_argument("invalid hyper-connection write buffers");
    for(int b=0;b<s.branches;++b)for(int j=0;j<s.hidden;++j){
        auto& x=residual[b*s.hidden+j];x=std::fma(injection[b],output[j],x);
    }
}
} // namespace qwen4
