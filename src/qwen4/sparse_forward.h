#pragma once
#include "sparse_forward_shape.h"
#include "kv_cache.h"
#include <cuda_runtime_api.h>

namespace qwen4 {
// Candidate upstream-compatible separate matrices, not checkpoint bindings.
struct SparseForwardWeights {
    const uint16_t *q,*k,*v,*gate,*out,*iq,*ik;
    NativeParam qnorm,knorm,iqnorm,iknorm;
};
struct SparseForwardScratch {
    float *q,*k,*v,*gate,*qr,*kr,*iq,*ik,*iqr,*scores,*attention,*weighted,*probabilities;
    uint16_t *k16,*v16;
    int* ids;
    size_t selection_capacity; // elements in BOTH ids and probabilities
};
// Persistent buffers per sparse layer. Raw keys ring [block_rows,index_dim],
// pooled keys [floor(cache capacity/block_rows),index_dim].
// No independent committed length: position is derived from KV cache.
// Valid only for append/retry; earlier truncation requires restoring index
// ring if the overwritten block overlaps the retained tail.
struct SparseIndexState {
    uint16_t *raw_ring,*pooled;
    size_t raw_elements,pooled_elements;
};
// Synchronous correctness-first forward. Current CUDA device must own
// cache and all disjoint device buffers. Scratch sizes: q/qr/gate/attention/
// weighted=query_heads*dim; k/kr/v/k16/v16=kv_heads*dim;
// iq/iqr=index_heads*index_dim; ik=index_dim; scores=complete_blocks.
// Input/output length hidden. Caller must finish prior device work.
// On failure after append, restores only this layer's logical KV length;
// current index slot may contain retryable bytes. No speculative rollback.
void sparse_forward(SparseForwardShape s,SparseForwardWeights w,SparseForwardScratch t,
                    SparseIndexState index,KvCache& cache,int layer,
                    const float* input,float* output,cudaStream_t stream);
}
