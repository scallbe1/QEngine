#pragma once
#include "engram_reference.h"
#include "engram_table.h"
#include <cuda_runtime_api.h>
namespace qwen4 {
// Caller-owned disjoint GPU buffers. Key/norm/gated/normalized/residual
// width=branches*hidden; value=hidden; conv=[width,taps]; key=[width,embedding];
// value projection=[hidden,embedding]; history=[history_rows,width] oldest first.
// Embedding input is device BF16. State commits immediately, no rollback.
void engram_apply(EngramShape s,EngramWeights w,EngramScratch t,
                  const uint16_t* embedding,float* residual,float* history,cudaStream_t stream);
// Explicit host row IDs, original BF16 gather and synchronous host staging.
// The supplied device embedding has s.embedding elements. Table must outlive
// call; no implicit hash assumptions or quantization.
void engram_gather_apply(const EngramTable& table,const std::vector<uint64_t>& ids,
                         EngramShape s,EngramWeights w,EngramScratch t,uint16_t* embedding,
                         float* residual,float* history,cudaStream_t stream);
struct BlockEngram {
    const EngramTable* table;
    std::vector<uint64_t> ids;
    EngramShape shape;
    EngramWeights weights;
    EngramScratch scratch;
    uint16_t* embedding;
    float* history;
};
}
