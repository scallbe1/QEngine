#include "bf16_expert.h"
#include "bf16_expert_reference.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace qwen4 {
namespace {
constexpr int threads = 256;
__device__ float expand(uint16_t bits) {
    return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}
__device__ float reduce(float value, float* shared) {
    const int t = threadIdx.x;
    shared[t] = value;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride /= 2) {
        if (t < stride) shared[t] += shared[t + stride];
        __syncthreads();
    }
    return shared[0];
}
__global__ void gate_up_kernel(const uint16_t* gate, const uint16_t* up,
                               const float* input, float* scratch, int hidden) {
    const size_t offset = static_cast<size_t>(blockIdx.x) * hidden;
    float g = 0.f, u = 0.f;
    for (int j = threadIdx.x; j < hidden; j += threads) {
        const float x = input[j];
        g = fmaf(expand(gate[offset + j]), x, g);
        u = fmaf(expand(up[offset + j]), x, u);
    }
    __shared__ float gs[threads], us[threads];
    g = reduce(g, gs);
    u = reduce(u, us);
    if (threadIdx.x == 0) {
        const float e = expf(-fabsf(g));
        const float s = g >= 0.f ? g / (1.f + e) : g * e / (1.f + e);
        scratch[blockIdx.x] = s * u;
    }
}
__global__ void down_kernel(const uint16_t* down, const float* scratch,
                            float* output, int intermediate) {
    const size_t offset = static_cast<size_t>(blockIdx.x) * intermediate;
    float sum = 0.f;
    for (int j = threadIdx.x; j < intermediate; j += threads)
        sum = fmaf(expand(down[offset + j]), scratch[j], sum);
    __shared__ float shared[threads];
    sum = reduce(sum, shared);
    if (threadIdx.x == 0) output[blockIdx.x] = sum;
}
void check_launch(const char* name) {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(status));
}
} // namespace

void bf16_expert_forward(const uint16_t* gate, const uint16_t* up,
                         const uint16_t* down, const float* input,
                         float* scratch, float* output,
                         int hidden, int intermediate, cudaStream_t stream) {
    validate_expert_shape(hidden, intermediate);
    if (!gate || !up || !down || !input || !scratch || !output)
        throw std::invalid_argument("null expert buffer");
    gate_up_kernel<<<intermediate, threads, 0, stream>>>(gate, up, input, scratch, hidden);
    check_launch("BF16 expert gate/up");
    down_kernel<<<hidden, threads, 0, stream>>>(down, scratch, output, intermediate);
    check_launch("BF16 expert down");
}
} // namespace qwen4
