#pragma once
#include "hc_reference.h"
#include <algorithm>

namespace qwen4 {
struct TokenShape {
    int hidden, branches, vocab;
    void validate() const {
        if(hidden<=0||hidden>8192||branches<=0||branches>8||vocab<=0||vocab>1048576)
            throw std::invalid_argument("invalid token IO shape");
    }
    int width() const{return hidden*branches;}
};
inline void embed_reference(TokenShape s,const uint16_t* table,int token,float* residual){
    s.validate();
    if(!table||!residual||token<0||token>=s.vocab)
        throw std::invalid_argument("invalid token embedding");
    const auto* row=table+static_cast<size_t>(token)*s.hidden;
    for(int b=0;b<s.branches;++b)
        for(int j=0;j<s.hidden;++j)residual[b*s.hidden+j]=bf16_to_float(row[j]);
}
// A contiguous vocabulary slice is a view into original BF16 rows;
// no row permutation, draft-vocabulary restriction, or implicit tying.
inline void validate_vocab_slice(TokenShape s,int first,int count){
    s.validate();
    if(first<0||count<=0||first>=s.vocab||count>s.vocab-first)
        throw std::invalid_argument("invalid vocabulary slice");
}
inline void vocabulary_reference(TokenShape s,const uint16_t* head,int first,int count,
                                 const float* mixed,float* logits){
    validate_vocab_slice(s,first,count);
    if(!head||!mixed||!logits||mixed==logits)
        throw std::invalid_argument("invalid vocabulary buffers");
    delta_projection_reference(head+static_cast<size_t>(first)*s.hidden,mixed,logits,count,s.hidden);
}
inline int greedy_token(const float* logits,int count,int first=0){
    if(!logits||count<=0||first<0||first>1048576||count>1048576-first)
        throw std::invalid_argument("invalid logits range");
    int best=0;
    for(int i=0;i<count;++i){
        if(!std::isfinite(logits[i]))throw std::invalid_argument("nonfinite logits");
        if(logits[i]>logits[best])best=i;
    }
    return first+best;
}
}
