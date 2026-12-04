#pragma once
#include "block_schedule.h"
#include "hc.h"
#include "engram_compute.h"
#include "bf16_moe.h"
#include "moe_routing_reference.h"
#include "delta_forward.h"
#include "sparse_forward.h"

namespace qwen4 {
struct BlockWeights {
    HcWeights mixer_hc,moe_hc;
    NativeParam router; // [expert count,hidden]
    std::vector<ExpertWeights> experts; // host descriptors, GPU payloads
    NativeParam shared_gate; // optional [1,hidden]
    ExpertWeights shared;
    int topk,intermediate; // shared and routed experts use same width here
    RoutingPolicy policy;
};
struct BlockScratch {
    HcScratch hc;
    float *mixed,*injection,*output,*logits,*expert_mid,*expert_out;
    int trace_layer=-1; // optional first-token activation diagnostics
};
struct DeltaBlockMixer {
    DeltaForwardShape shape;
    DeltaForwardWeights weights;
    DeltaForwardScratch scratch;
    float *history,*state;
    float epsilon;
};
struct SparseBlockMixer {
    SparseForwardShape shape;
    SparseForwardWeights weights;
    SparseForwardScratch scratch;
    SparseIndexState index;
    KvCache* cache;
    int layer;
};
// Synchronous single-token candidate block; caller owns all weights,
// states and scratch on current device. Scratch hc reused for two reads;
// mixed/output/expert_out=hidden, injection=branches,
// logits=expert count + (shared_gate != nullptr), expert_mid=intermediate.
// Residual width=branches*hidden. Buffers disjoint. On ANY execution
// exception progress becomes poisoned; restore all state before reuse.
// Engram and embedding/final head are not part of this wrapper.
void transformer_block(HcShape shape,const BlockWeights& weights,BlockScratch scratch,
                       DeltaBlockMixer mixer,BlockProgress& progress,int position,
                       float* residual,cudaStream_t stream,const BlockEngram* engram=nullptr);
void transformer_block(HcShape shape,const BlockWeights& weights,BlockScratch scratch,
                       SparseBlockMixer mixer,BlockProgress& progress,int position,
                       float* residual,cudaStream_t stream,const BlockEngram* engram=nullptr);
}
