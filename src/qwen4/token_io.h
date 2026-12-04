#pragma once
#include "token_io_reference.h"
#include "hc.h"
#include <cuda_runtime_api.h>

namespace qwen4 {
// Device table [vocab,hidden], original BF16; residual [branches,hidden].
// Caller supplies all disjoint buffers and current CUDA device.
void embed_token(TokenShape s,const uint16_t* table,int token,float* residual,cudaStream_t stream);
// Optional vocabulary slicing operates on full table pointer. No quantization.
void vocabulary_logits(TokenShape s,const uint16_t* head,int first,int count,
                       const float* mixed,float* logits,cudaStream_t stream);
// Final learned HC read (no injection matrix), then vocabulary projection.
// Final norm is the per-branch HC RMS norm, not an extra unverified norm.
// Scratch same as hc_read, except down length rank only and no injection.
// Stream ordered; caller synchronizes and checks output before use.
void token_logits(TokenShape s,HcShape hc,HcWeights weights,HcScratch scratch,
                  const float* residual,float* mixed,const uint16_t* head,
                  int first,int count,float* logits,cudaStream_t stream);
}
