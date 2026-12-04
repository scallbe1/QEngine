#pragma once
#include "sparse_index_reference.h"
#include <cuda_runtime_api.h>
namespace qwen4 {
// Device pointers are caller-owned; only completed block scores are written.
// A zero completed-block count permits null keys/scores and launches nothing.
// Nonfinite dot products produce NaN scores. Selection remains a host step;
// caller explicitly transfers/synchronizes before calling index_select.
void index_scores(IndexShape s,const float* q,const uint16_t* keys,
                  float* scores,cudaStream_t stream);
} // namespace qwen4
