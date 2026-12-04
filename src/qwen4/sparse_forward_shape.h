#pragma once
#include "rope_index_reference.h"
#include "sparse_index_reference.h"
#include "selected_attention_reference.h"

namespace qwen4 {
struct SparseForwardShape {
    int hidden, query_heads, kv_heads, dim, rotary, index_heads, index_dim,
        index_rotary, block_rows, top_blocks;
    double theta;
    float epsilon, norm_offset;
    IndexTies ties;
    void validate(int position) const {
        if(hidden<=0||hidden>65536||query_heads<=0||query_heads>256||
           kv_heads<=0||query_heads%kv_heads||dim<=0||dim>4096||
           query_heads*dim>65536||index_heads<=0||index_heads>32||
           index_dim<=0||index_dim>4096||index_heads*index_dim>65536)
            throw std::invalid_argument("invalid sparse mixer shape");
        validate_index_prep({dim,rotary,position,theta},epsilon,norm_offset);
        validate_index_prep({index_dim,index_rotary,position,theta},epsilon,norm_offset);
        IndexShape{index_heads,index_dim,block_rows,top_blocks,position}.validate();
        if(ties!=IndexTies::exact_budget&&ties!=IndexTies::include_threshold_ties)
            throw std::invalid_argument("invalid sparse mixer tie policy");
    }
};
inline std::vector<int> repeat_selected_rows(const std::vector<int>& rows,int heads,
                                              int position,size_t capacity) {
    if(heads<=0||heads>256||rows.empty()||rows.size()>65536||
       rows.size()>capacity/static_cast<size_t>(heads))
        throw std::invalid_argument("selected row scratch capacity exceeded");
    for(size_t i=0;i<rows.size();++i)
        if(rows[i]<0||rows[i]>position||(i&&rows[i]<=rows[i-1]))
            throw std::invalid_argument("invalid selected rows");
    std::vector<int> result;
    result.reserve(rows.size()*heads);
    for(int h=0;h<heads;++h)result.insert(result.end(),rows.begin(),rows.end());
    return result;
}
} // namespace qwen4
