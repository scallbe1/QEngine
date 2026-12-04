#pragma once
#include "gguf_weights.h"
#include <array>
#include <map>
namespace qwen4 {
struct GgufSpec {
    std::string dtype;
    std::vector<long long> shape; // logical, not GGML order
    int layer; // -1 embedding, -2 output, -3 host Engram, 0..40 block
    size_t bytes() const;
};
using GgufSpecs=std::map<std::string,GgufSpec>;
GgufSpecs qwen4_gguf_specs();
struct GgufConfig {
    std::array<uint64_t,3> multipliers;
    std::array<uint64_t,16> offsets,head_sizes;
    uint64_t eos;
};
GgufConfig validate_qwen4_gguf(const GgufWeights&);
struct StagePlan {
    int first,last; // half-open trunk range
    bool mtp;
    size_t weights,kv,index,state,reserve;
    size_t total() const {return weights+kv+index+state+reserve;}
};
std::vector<StagePlan> plan_qwen4_gguf(const GgufSpecs&,const std::vector<size_t>& capacities,
                                       size_t reserve,int context,bool mtp);
}
