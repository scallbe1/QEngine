#include "bf16_moe.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qwen4 {
namespace {
__global__ void accumulate(const float* src, float* dst, int hidden, float coefficient) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) dst[i] = fmaf(coefficient, src[i], dst[i]);
}
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
}
void bf16_moe_selected(const std::vector<SelectedExpert>& selected,
                       const float* input, float* scratch, float* expert_output,
                       float* output, int hidden, int intermediate, cudaStream_t stream) {
    if (hidden <= 0 || intermediate <= 0 || selected.empty() ||
        !input || !scratch || !expert_output || !output ||
        input == output || input == scratch || input == expert_output ||
        output == scratch || output == expert_output || scratch == expert_output)
        throw std::invalid_argument("invalid MoE buffers or shape");
    // Validate all entries before issuing any operation.
    for (const auto& e : selected) {
        if (!e.weights.gate || !e.weights.up || !e.weights.down ||
            !std::isfinite(e.coefficient) || e.coefficient < 0.f)
            throw std::invalid_argument("invalid selected expert");
    }
    check(cudaMemsetAsync(output, 0, static_cast<size_t>(hidden) * sizeof(float), stream),
          "MoE clear");
    for (const auto& e : selected) {
        if (e.coefficient == 0.f) continue;
        bf16_expert_forward(e.weights.gate, e.weights.up, e.weights.down, input,
                            scratch, expert_output, hidden, intermediate, stream);
        accumulate<<<1 + (hidden - 1) / 256, 256, 0, stream>>>(
            expert_output, output, hidden, e.coefficient);
        check(cudaGetLastError(), "MoE accumulate");
    }
}
} // namespace qwen4
