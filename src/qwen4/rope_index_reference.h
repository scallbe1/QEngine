#pragma once
#include "bf16_expert_reference.h"
#include "native_param.h"
#include <cmath>
#include <cstring>

namespace qwen4 {
struct RopeSpec {
    int dim, rotary, position;
    double theta;
    void validate() const {
        if(dim<=0||dim>4096||rotary<=0||rotary>dim||rotary%2||
           position<0||position>=1048576||!std::isfinite(theta)||theta<=1.0)
            throw std::invalid_argument("invalid native RoPE specification");
    }
};
// Round-to-nearest-even, preserve NaN rather than accidentally making infinity.
inline uint16_t bf16_round(float x) {
    uint32_t bits;
    std::memcpy(&bits,&x,sizeof(bits));
    if((bits&0x7fffffffU)>0x7f800000U)
        return static_cast<uint16_t>((bits>>16)|0x40U);
    return static_cast<uint16_t>((bits+0x7fffU+((bits>>16)&1U))>>16);
}
inline double rope_angle(RopeSpec s,int i) {
    return s.position*std::pow(s.theta,-2.0*i/s.rotary);
}
// Half-split rotation over the first rotary coordinates; no YaRN/scaling.
inline void rope_reference(RopeSpec s,const float* x,float* y) {
    s.validate();
    if(!x||!y||x==y)throw std::invalid_argument("invalid RoPE buffers");
    const int half=s.rotary/2;
    for(int i=0;i<half;++i){
        const double a=rope_angle(s,i),c=std::cos(a),n=std::sin(a);
        y[i]=static_cast<float>(x[i]*c-x[i+half]*n);
        y[i+half]=static_cast<float>(x[i]*n+x[i+half]*c);
    }
    for(int i=s.rotary;i<s.dim;++i)y[i]=x[i];
}
// Upstream candidate: RMS normalize with (offset + BF16 weight).
inline void index_norm_reference(const float* x,NativeParam w,float* y,
                                 int dim,float eps,float offset) {
    double ss=0;
    for(int i=0;i<dim;++i)ss+=static_cast<double>(x[i])*x[i];
    const double scale=1.0/std::sqrt(ss/dim+eps);
    for(int i=0;i<dim;++i)y[i]=static_cast<float>(x[i]*scale*(offset+w[i]));
}
inline void validate_index_prep(RopeSpec s,float eps,float offset) {
    s.validate();
    if(!std::isfinite(eps)||eps<=0||!std::isfinite(offset))
        throw std::invalid_argument("invalid index normalization");
}
inline void index_query_reference(RopeSpec s,const float* x,NativeParam w,
                                  float* y,float eps,float offset) {
    validate_index_prep(s,eps,offset);
    if(!x||!w||!y||x==y)throw std::invalid_argument("invalid index query buffers");
    std::vector<float> norm(s.dim);
    index_norm_reference(x,w,norm.data(),s.dim,eps,offset);
    rope_reference(s,norm.data(),y);
}
// Exactly one completed block; input already rounded to BF16.
// Mean is rounded to BF16 before normalization, output rounded to BF16.
inline void index_key_reference(RopeSpec s,const uint16_t* raw,NativeParam w,
                                uint16_t* y,int block_rows,float eps,float offset) {
    validate_index_prep(s,eps,offset);
    if(!raw||!w||!y||raw==y||w.bf16==y||block_rows<=0||block_rows>256||
       s.position%block_rows||s.position+block_rows>1048576)
        throw std::invalid_argument("invalid pooled index key arguments");
    std::vector<float> mean(s.dim),norm(s.dim),rot(s.dim);
    for(int i=0;i<s.dim;++i){
        float sum=0;
        for(int r=0;r<block_rows;++r)sum+=bf16_to_float(raw[r*s.dim+i]);
        mean[i]=bf16_to_float(bf16_round(sum/block_rows));
    }
    index_norm_reference(mean.data(),w,norm.data(),s.dim,eps,offset);
    rope_reference(s,norm.data(),rot.data());
    for(int i=0;i<s.dim;++i)y[i]=bf16_round(rot[i]);
}
} // namespace qwen4
