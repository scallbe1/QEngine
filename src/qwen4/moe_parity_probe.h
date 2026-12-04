#pragma once
#include "moe_routing_reference.h"
#include <limits>
namespace qwen4 {
// Round finite FP32 activations to BF16 using round-to-nearest-even.
// Diagnostic policy only; the CUDA execution path is unchanged.
inline float probe_bf16_round(float x){
    if(!std::isfinite(x))throw std::invalid_argument("nonfinite probe activation");
    uint32_t bits;
    std::memcpy(&bits,&x,sizeof(bits));
    bits+=0x7fffu+((bits>>16)&1u);
    return bf16_to_float(static_cast<uint16_t>(bits>>16));
}
inline std::vector<float> probe_activation(const std::vector<float>& x,bool round){
    auto y=x;
    if(round)for(auto& v:y)v=probe_bf16_round(v);
    return y;
}
inline std::vector<float> probe_expert(const uint16_t* gate,const uint16_t* up,const uint16_t* down,
                                       const std::vector<float>& input,int intermediate,bool round){
    const int hidden=static_cast<int>(input.size());
    validate_expert_shape(hidden,intermediate);
    auto x=probe_activation(input,round);
    std::vector<float> mid(intermediate),out(hidden);
    for(int i=0;i<intermediate;++i){
        const size_t offset=static_cast<size_t>(i)*hidden;
        mid[i]=silu(reference_dot(gate+offset,x.data(),hidden))*reference_dot(up+offset,x.data(),hidden);
    }
    mid=probe_activation(mid,round);
    for(int i=0;i<hidden;++i)
        out[i]=reference_dot(down+static_cast<size_t>(i)*intermediate,mid.data(),intermediate);
    return out;
}
inline double probe_relative_l2(const std::vector<float>& reference,const std::vector<float>& actual){
    if(reference.empty()||reference.size()!=actual.size())throw std::invalid_argument("probe width mismatch");
    double ss=0,error=0;
    for(size_t i=0;i<reference.size();++i){
        if(!std::isfinite(reference[i])||!std::isfinite(actual[i]))throw std::invalid_argument("nonfinite probe output");
        const double r=reference[i],v=actual[i]-r;
        ss+=r*r;error+=v*v;
    }
    return ss?std::sqrt(error/ss):(error?std::numeric_limits<double>::infinity():0.);
}
}
