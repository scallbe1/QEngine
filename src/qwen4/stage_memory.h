#pragma once
#include "gguf_schema.h"
#include <algorithm>
namespace qwen4 {
inline bool stage_has_delta(const StagePlan& p){
    for(int i=p.first;i<p.last;++i)if(i%4!=3)return true;
    return false;
}
inline int stage_sparse_layers(const StagePlan& p){
    int n=p.mtp?1:0;
    for(int i=p.first;i<p.last;++i)if(i%4==3)++n;
    return n;
}
inline size_t stage_selection_elements(int context){
    if(context<=0||context>1048576)throw std::invalid_argument("invalid context");
    return size_t(16)*std::min(context,2051);
}
inline size_t stage_scratch_bytes(const StagePlan& p,int context){
    const size_t sel=stage_selection_elements(context);
    // Residual, shared block scratch, output vocabulary on the last stage.
    size_t floats=8192+8192+260+256+8192+2048+4+2048+257+512+2048;
    size_t words=0,ids=0;
    if(p.last==40)floats+=248320;
    if(stage_has_delta(p))floats+=8192+8192+32+32+4096+2048+2048+32+32+4096+4096;
    if(stage_sparse_layers(p)){
        floats+=4096+512+512+4096+4096+512+512+128+512+
                 std::max(1,context/4)+4096+4096+sel;
        words+=1024;ids+=sel;
    }
    if(p.first<=1&&p.last>1){floats+=2048+8192+2048+8192+8192;words+=2048;}
    return floats*sizeof(float)+words*sizeof(uint16_t)+ids*sizeof(int);
}
}
