#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace qwen4 {
// Correctness-first, single-token expert forward, row-major BF16 gate/up/down
// weights; FP32 input, scratch [intermediate], output [hidden]. All pointers
// are distinct, on the caller's current CUDA device, and valid until stream
// completion. Supports separate gate/up pointers into a contiguous fused
// [2*intermediate, hidden] allocation, once that layout is verified.
// No allocations, implicit quantization, or stream synchronization.
void bf16_expert_forward(const uint16_t* gate, const uint16_t* up,
                         const uint16_t* down, const float* input,
                         float* scratch, float* output,
                         int hidden, int intermediate, cudaStream_t stream);
} // namespace qwen4
