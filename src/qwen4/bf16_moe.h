#pragma once
#include "bf16_expert.h"
#include <vector>

namespace qwen4 {
struct ExpertWeights {
    const uint16_t* gate;
    const uint16_t* up;
    const uint16_t* down;
};
struct SelectedExpert {
    ExpertWeights weights;
    float coefficient;
};

// Host-selected experts, all weights on the current CUDA device. Coefficients
// are explicit, including an optional shared expert. Scratch is reused across
// experts in stream order. No allocation, quantization, or synchronization.
// Input, intermediate scratch, expert_output, and output are distinct device
// buffers with lengths hidden, intermediate, hidden, hidden respectively.
void bf16_moe_selected(const std::vector<SelectedExpert>& selected,
                       const float* input, float* scratch, float* expert_output,
                       float* output, int hidden, int intermediate, cudaStream_t stream);
} // namespace qwen4
