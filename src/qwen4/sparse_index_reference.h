#pragma once
#include "bf16_expert_reference.h"
#include <algorithm>
#include <numeric>
#include <limits>

namespace qwen4 {
struct IndexShape {
    int heads, dim, block_rows, top_blocks, position;
    int complete_blocks() const { return (position+1)/block_rows; }
    void validate() const {
        if(heads<=0||heads>32||dim<=0||dim>4096||block_rows<=0||block_rows>256||
           top_blocks<=0||top_blocks>65536||position<0||position>=1048576)
            throw std::invalid_argument("invalid sparse index shape");
    }
};
enum class IndexTies { exact_budget, include_threshold_ties };

// Q [heads,dim], pooled BF16 K [complete_blocks,dim]. Caller prepares
// normalized/rotated keys and queries. No score for the incomplete tail.
inline std::vector<float> index_scores_reference(IndexShape s,const float* q,
                                                   const uint16_t* keys) {
    s.validate();
    const int n=s.complete_blocks();
    if(!q||(n&&!keys))throw std::invalid_argument("null sparse index buffer");
    std::vector<float> scores(n);
    for(int b=0;b<n;++b){
        double score=0;
        for(int h=0;h<s.heads;++h){
            double dot=0;
            for(int d=0;d<s.dim;++d)
                dot+=static_cast<double>(q[static_cast<size_t>(h)*s.dim+d])*
                     bf16_to_float(keys[static_cast<size_t>(b)*s.dim+d]);
            if(!std::isfinite(dot))throw std::invalid_argument("nonfinite index score");
            score+=std::max(dot,0.0);
        }
        scores[b]=static_cast<float>(score/std::sqrt(static_cast<double>(s.dim)));
        if(!std::isfinite(scores[b]))throw std::invalid_argument("nonfinite index score");
    }
    return scores;
}

// Return sorted unique causal token IDs. Exact budget breaks ties by earlier
// block ID; threshold ties mirror upstream compaction and may exceed budget.
// All visible rows are returned when the completed blocks fit the budget.
inline std::vector<int> index_select(IndexShape s,const std::vector<float>& scores,
                                     IndexTies ties) {
    s.validate();
    if(ties!=IndexTies::exact_budget&&ties!=IndexTies::include_threshold_ties)
        throw std::invalid_argument("invalid tie policy");
    const int n=s.complete_blocks();
    if(scores.size()!=static_cast<size_t>(n))
        throw std::invalid_argument("index score length mismatch");
    for(float x:scores)if(!std::isfinite(x)||x<0.f)
        throw std::invalid_argument("invalid index score");
    std::vector<int> blocks(n);
    std::iota(blocks.begin(),blocks.end(),0);
    if(n>s.top_blocks){
        const auto less=[&](int a,int b){
            return scores[a]==scores[b]?a<b:scores[a]>scores[b];
        };
        std::partial_sort(blocks.begin(),blocks.begin()+s.top_blocks,blocks.end(),less);
        if(ties==IndexTies::exact_budget)blocks.resize(s.top_blocks);
        else{
            const float threshold=scores[blocks[s.top_blocks-1]];
            blocks.erase(std::remove_if(blocks.begin(),blocks.end(),
                [&](int b){return scores[b]<threshold;}),blocks.end());
        }
        std::sort(blocks.begin(),blocks.end());
    }
    const int tail=s.position+1-n*s.block_rows;
    std::vector<int> rows;
    rows.reserve(blocks.size()*s.block_rows+tail);
    for(int b:blocks)for(int i=0;i<s.block_rows;++i)rows.push_back(b*s.block_rows+i);
    for(int p=n*s.block_rows;p<=s.position;++p)rows.push_back(p);
    return rows;
}
} // namespace qwen4
