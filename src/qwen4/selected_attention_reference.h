#pragma once
#include "bf16_expert_reference.h"
#include <limits>

namespace qwen4 {
enum class Kv16 { fp16, bf16 };
struct AttentionShape {
    int query_heads, kv_heads, dim, rows, selected, position;
    void validate() const {
        if(query_heads<=0||query_heads>256||kv_heads<=0||query_heads%kv_heads||
           dim<=0||dim>4096||rows<=0||rows>1048576||position<0||position>=rows||
           selected<=0||selected>position+1||selected>65536)
            throw std::invalid_argument("invalid selected attention shape");
    }
};
inline void validate_format(Kv16 format) {
    if(format!=Kv16::fp16&&format!=Kv16::bf16)
        throw std::invalid_argument("invalid KV format");
}
inline float kv16_float(uint16_t x,Kv16 format) {
    if(format==Kv16::bf16) return bf16_to_float(x);
    const int e=(x>>10)&31, m=x&1023;
    float v;
    if(e==0) v=std::ldexp(static_cast<float>(m),-24);
    else if(e==31) v=m?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity();
    else v=std::ldexp(static_cast<float>(1024+m),e-25);
    return x&0x8000?-v:v;
}
// Cache [rows,kv_heads,dim], Q/output [query_heads,dim], selected IDs
// [query_heads,selected]. IDs are ascending, unique and causal.
inline void selected_attention_reference(AttentionShape s,Kv16 format,const float* q,
                                         const uint16_t* k,const uint16_t* v,
                                         const int* ids,float* output,float scale) {
    s.validate();validate_format(format);
    if(!q||!k||!v||!ids||!output||!std::isfinite(scale)||scale<=0)
        throw std::invalid_argument("invalid selected attention arguments");
    for(int h=0;h<s.query_heads;++h) {
        const int* list=ids+static_cast<size_t>(h)*s.selected;
        for(int j=0;j<s.selected;++j)
            if(list[j]<0||list[j]>s.position||(j&&list[j]<=list[j-1]))
                throw std::invalid_argument("noncausal or unordered attention row");
    }
    std::vector<double> scores(s.selected);
    for(int h=0;h<s.query_heads;++h) {
        const int kh=h/(s.query_heads/s.kv_heads);
        const int* list=ids+static_cast<size_t>(h)*s.selected;
        const float* qh=q+static_cast<size_t>(h)*s.dim;
        float* out=output+static_cast<size_t>(h)*s.dim;
        double maximum=-std::numeric_limits<double>::infinity();
        for(int j=0;j<s.selected;++j) {
            const size_t base=(static_cast<size_t>(list[j])*s.kv_heads+kh)*s.dim;
            double dot=0;
            for(int d=0;d<s.dim;++d) dot+=static_cast<double>(qh[d])*kv16_float(k[base+d],format);
            scores[j]=dot*scale;
            if(!std::isfinite(scores[j])) throw std::invalid_argument("non-finite attention score");
            maximum=std::fmax(maximum,scores[j]);
        }
        double denom=0;
        for(double& x:scores){x=std::exp(x-maximum);denom+=x;}
        for(int d=0;d<s.dim;++d) {
            double sum=0;
            for(int j=0;j<s.selected;++j) {
                const size_t base=(static_cast<size_t>(list[j])*s.kv_heads+kh)*s.dim;
                sum+=scores[j]*kv16_float(v[base+d],format);
            }
            out[d]=static_cast<float>(sum/denom);
        }
    }
}
} // namespace qwen4
