#pragma once
#include "selected_attention_reference.h"
#include <cuda_runtime_api.h>

namespace qwen4 {
// Device buffers, disjoint and caller-owned, on current device.
// Cache [rows,kv_heads,dim]; Q/output [query_heads,dim];
// ids and scratch [query_heads,selected]. IDs must be sorted unique,
// within [0,position]. Invalid device IDs or nonfinite scores yield NaN
// output for that head, without out-of-bounds cache access. Caller must
// check outputs before committing tokens. Q/K already rotary-transformed.
// No cache writes, selection policy, allocation or synchronization.
void selected_attention(AttentionShape s,Kv16 format,const float* q,
                        const uint16_t* k,const uint16_t* v,const int* ids,
                        float* scratch,float* output,float scale,cudaStream_t stream);
} // namespace qwen4
