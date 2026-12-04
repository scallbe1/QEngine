#pragma once
#include "delta_step_reference.h"
#include <cuda_runtime_api.h>

namespace qwen4 {
// Single committed token. All pointers are disjoint device buffers on the
// current device and valid until stream completion. FP32 state is updated
// in place; caller initializes it and supplies valid normalized Q/K and
// finite decay/beta in [0,1]. No allocation or synchronization.
// Speculative rollback is NOT supported by this primitive.
void delta_step(DeltaShape shape, const float* q, const float* k,
                const float* v, const float* decay, const float* beta,
                float* state, float* output, cudaStream_t stream);
} // namespace qwen4
