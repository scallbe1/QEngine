#include "delta_step.h"
#include <cuda_runtime.h>
#include <string>

namespace qwen4 {
namespace {
__global__ void step_kernel(DeltaShape shape, const float* q, const float* k,
                            const float* v, const float* decay, const float* beta,
                            float* state, float* output) {
    const int h = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= shape.value_dim) return;
    const int kh = h / (shape.value_heads / shape.key_heads);
    const float* qh = q + static_cast<size_t>(kh) * shape.key_dim;
    const float* kk = k + static_cast<size_t>(kh) * shape.key_dim;
    float* sh = state + static_cast<size_t>(h) * shape.key_dim * shape.value_dim;
    float mem = 0.f;
    for (int i = 0; i < shape.key_dim; ++i) {
        float& s = sh[static_cast<size_t>(i) * shape.value_dim + j];
        s *= decay[h];
        mem = fmaf(s, kk[i], mem);
    }
    const size_t pos = static_cast<size_t>(h) * shape.value_dim + j;
    const float delta = beta[h] * (v[pos] - mem);
    float y = 0.f;
    for (int i = 0; i < shape.key_dim; ++i) {
        float& s = sh[static_cast<size_t>(i) * shape.value_dim + j];
        s = fmaf(kk[i], delta, s);
        y = fmaf(s, qh[i], y);
    }
    output[pos] = y;
}
}
void delta_step(DeltaShape shape, const float* q, const float* k,
                const float* v, const float* decay, const float* beta,
                float* state, float* output, cudaStream_t stream) {
    shape.validate();
    if (!q || !k || !v || !decay || !beta || !state || !output)
        throw std::invalid_argument("null DeltaNet buffer");
    step_kernel<<<dim3((shape.value_dim + 127) / 128, shape.value_heads),128,0,stream>>>(
        shape,q,k,v,decay,beta,state,output);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeltaNet step: ") + cudaGetErrorString(status));
}
} // namespace qwen4
