#pragma once
#include "block_schedule.h"
#include <cmath>
#include <cstdint>
#include <vector>
namespace qwen4 {
struct PipelineSequence {
    BlockProgress progress;
    int context;
    uint64_t previous,older;
    explicit PipelineSequence(int capacity,uint64_t eos=248044):context(capacity),previous(eos),older(eos){
        if(capacity<=0||capacity>1048576||eos>=248320)throw std::invalid_argument("invalid sequence parameters");
    }
};
// A failed stage may have updated its state. Poison the whole model
// rather than retrying on a partially committed pipeline.
template<class Forward>
std::vector<float> run_pipeline_token(PipelineSequence& seq,int token,int stages,Forward forward){
    const int position=seq.progress.next_position;
    seq.progress.require(position);
    if(position>=seq.context||token<0||token>=248320||stages<=0||stages>4)
        throw std::invalid_argument("invalid pipeline token or context");
    seq.progress.poisoned=true;
    std::vector<float> values;
    for(int i=0;i<stages;++i){
        values=forward(i,token,position,seq.previous,seq.older,values);
        if(values.size()!=static_cast<size_t>(i+1==stages?248320:8192))
            throw std::runtime_error("pipeline stage output width mismatch");
        for(float x:values)if(!std::isfinite(x))throw std::runtime_error("nonfinite pipeline output");
    }
    seq.older=seq.previous;seq.previous=static_cast<uint64_t>(token);
    ++seq.progress.next_position;seq.progress.poisoned=false;
    return values;
}
}
