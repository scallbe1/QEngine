#include "../src/qwen4/token_io_reference.h"
#include <cassert>
int main(){
    using namespace qwen4;
    TokenShape s{2,2,3};
    const uint16_t table[]={0x3f80,0,0,0x4000,0xbf80,0x3f80};
    float residual[4]{},mixed[]={0.5f,1.f},logits[3]{};
    embed_reference(s,table,1,residual);
    assert(residual[0]==0&&residual[1]==2&&residual[2]==0&&residual[3]==2);
    vocabulary_reference(s,table,0,3,mixed,logits);
    assert(logits[0]==0.5f&&logits[1]==2.f&&logits[2]==0.5f);
    assert(greedy_token(logits,3)==1);
    vocabulary_reference(s,table,1,2,mixed,logits);
    assert(greedy_token(logits,2,1)==1);
    bool bad=false;
    try{embed_reference(s,table,3,residual);}catch(const std::invalid_argument&){bad=true;}
    assert(bad);bad=false;
    try{vocabulary_reference(s,table,2,2,mixed,logits);}catch(const std::invalid_argument&){bad=true;}
    assert(bad);
    const float tie[]={1,1,0};
    assert(greedy_token(tie,3)==0);
    HcShape hc{2,2,1,1e-6f,1.f};
    const uint16_t norm[4]{},down[4]{},up[4]{};
    float n[4]{},d[1]{},l[1]{},g[4]{};
    hc_read_reference(hc,{norm,down,up},{n,d,l,g},residual,mixed,nullptr,false);
    assert(mixed[0]==0.f&&mixed[1]==bf16_to_float(bf16_round(0.5f*bf16_to_float(bf16_round(std::sqrt(2.f))))));
    vocabulary_reference(s,table,0,3,mixed,logits);
    assert(greedy_token(logits,3)==1);
}
