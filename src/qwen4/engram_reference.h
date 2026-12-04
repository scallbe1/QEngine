#pragma once
#include "hc_reference.h"
#include <array>
#include <algorithm>
#include <limits>

namespace qwen4 {
struct EngramHashHead { uint64_t offset,rows; bool trigram; };
// Explicit candidate upstream hash: wrap multiplication to 64 bits,
// signed mathematical modulo, and EOS boundary for third token.
inline uint64_t signed_mod(uint64_t bits,uint64_t divisor){
    if(!divisor||divisor>static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        throw std::invalid_argument("invalid Engram modulus");
    if(!(bits>>63))return bits%divisor;
    const uint64_t r=(uint64_t(0)-bits)%divisor;
    return r?divisor-r:0;
}
inline std::vector<uint64_t> engram_rows(uint64_t current,uint64_t previous,uint64_t older,
        uint64_t eos,const std::array<uint64_t,3>& multipliers,
        const std::vector<EngramHashHead>& heads,uint64_t table_rows){
    if(heads.empty()||heads.size()>256||!table_rows)
        throw std::invalid_argument("invalid Engram hash configuration");
    const uint64_t big=current*multipliers[0] ^ previous*multipliers[1];
    const uint64_t tri=big ^ (previous==eos?eos:older)*multipliers[2];
    std::vector<uint64_t> ids;
    for(auto h:heads){
        if(h.offset>table_rows||h.rows>table_rows-h.offset)
            throw std::invalid_argument("Engram hash range outside table");
        ids.push_back(h.offset+signed_mod(h.trigram?tri:big,h.rows));
    }
    return ids;
}
struct EngramShape {
    int hidden,branches,embedding,taps,dilation;
    float epsilon,norm_offset;
    bool zero_dot_is_zero=false;
    int width() const{return hidden*branches;}
    int history_rows() const{return (taps-1)*dilation;}
    void validate() const{
        if(hidden<=0||hidden>8192||branches<=0||branches>8||
           embedding<=0||embedding>65536||taps<2||taps>16||dilation<=0||dilation>16||
           !std::isfinite(epsilon)||epsilon<=0||!std::isfinite(norm_offset))
            throw std::invalid_argument("invalid Engram shape");
    }
};
struct EngramWeights {
    const uint16_t *key,*value;
    NativeParam key_norm,query_norm,conv_norm;
    const uint16_t *conv;
};
struct EngramScratch {
    float *embedding,*key,*value,*gated,*normalized;
};
inline void validate_engram(EngramShape s,EngramWeights w,EngramScratch t,float* residual,float* history){
    s.validate();
    if(!w.key||!w.value||!w.key_norm||!w.query_norm||!w.conv_norm||!w.conv||
       !t.embedding||!t.key||!t.value||!t.gated||!t.normalized||!residual||!history)
        throw std::invalid_argument("missing Engram buffers");
    const float* ptrs[]={t.embedding,t.key,t.value,t.gated,t.normalized,residual,history};
    for(size_t i=0;i<7;++i)for(size_t j=0;j<i;++j)
        if(ptrs[i]==ptrs[j])throw std::invalid_argument("aliased Engram buffers");
}
inline void engram_reference(EngramShape s,EngramWeights w,EngramScratch t,
                              const uint16_t* embedding,float* residual,float* history){
    validate_engram(s,w,t,residual,history);
    if(!embedding)throw std::invalid_argument("missing Engram embedding");
    for(int i=0;i<s.embedding;++i)t.embedding[i]=bf16_to_float(embedding[i]);
    delta_projection_reference(w.key,t.embedding,t.key,s.width(),s.embedding);
    delta_projection_reference(w.value,t.embedding,t.value,s.hidden,s.embedding);
    for(int b=0;b<s.branches;++b){
        const int off=b*s.hidden;
        double sk=0,sq=0;
        for(int j=0;j<s.hidden;++j){
            const double k=t.key[off+j],q=residual[off+j];sk+=k*k;sq+=q*q;
        }
        const double ik=1/std::sqrt(sk/s.hidden+s.epsilon),iq=1/std::sqrt(sq/s.hidden+s.epsilon);
        double dot=0;
        for(int j=0;j<s.hidden;++j){
            const int i=off+j;
            dot+=t.key[i]*ik*(s.norm_offset+w.key_norm[i])*
                 residual[i]*iq*(s.norm_offset+w.query_norm[i]);
        }
        dot/=std::sqrt(static_cast<double>(s.hidden));
        const float gate=delta_sigmoid(s.zero_dot_is_zero&&dot==0.0?0.f:static_cast<float>(std::copysign(std::sqrt(std::max(std::fabs(dot),1e-6)),dot)));
        for(int j=0;j<s.hidden;++j)t.gated[off+j]=gate*t.value[j];
        index_norm_reference(t.gated+off,w.conv_norm+off,t.normalized+off,s.hidden,s.epsilon,s.norm_offset);
    }
    for(int i=0;i<s.width();++i){
        float y=0;
        for(int j=0;j<s.taps-1;++j)y=std::fma(bf16_to_float(w.conv[i*s.taps+j]),
                                            history[j*s.dilation*s.width()+i],y);
        y=std::fma(bf16_to_float(w.conv[i*s.taps+s.taps-1]),t.normalized[i],y);
        residual[i]+=t.gated[i]+silu(y);
        for(int j=0;j<s.history_rows()-1;++j)history[j*s.width()+i]=history[(j+1)*s.width()+i];
        history[(s.history_rows()-1)*s.width()+i]=t.normalized[i];
    }
}
}
