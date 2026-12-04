#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace qwen4 {
// State [value_heads, key_dim, value_dim], Q/K [key_heads, key_dim],
// V/output [value_heads, value_dim], decay/beta [value_heads].
// Q/K are already normalized and Q scaled by the caller. GQA head
// mapping is contiguous groups of value heads per key head.
struct DeltaShape {
    int key_heads, value_heads, key_dim, value_dim;
    void validate() const {
        if (key_heads <= 0 || value_heads <= 0 || key_dim <= 0 || value_dim <= 0 ||
            value_heads % key_heads || key_heads > 256 || value_heads > 256 ||
            key_dim > 4096 || value_dim > 4096)
            throw std::invalid_argument("invalid DeltaNet dimensions");
    }
};

inline void delta_step_reference(DeltaShape shape, const float* q, const float* k,
                                 const float* v, const float* decay, const float* beta,
                                 float* state, float* output) {
    shape.validate();
    if (!q || !k || !v || !decay || !beta || !state || !output)
        throw std::invalid_argument("null DeltaNet buffer");
    for (int h = 0; h < shape.value_heads; ++h)
        if (!std::isfinite(decay[h]) || decay[h] < 0.f || decay[h] > 1.f ||
            !std::isfinite(beta[h]) || beta[h] < 0.f || beta[h] > 1.f)
            throw std::invalid_argument("invalid DeltaNet decay or beta");
    for (int h = 0; h < shape.value_heads; ++h) {
        const int kh = h / (shape.value_heads / shape.key_heads);
        const float* qh = q + static_cast<size_t>(kh) * shape.key_dim;
        const float* kk = k + static_cast<size_t>(kh) * shape.key_dim;
        float* sh = state + static_cast<size_t>(h) * shape.key_dim * shape.value_dim;
        for (int j = 0; j < shape.value_dim; ++j) {
            float mem = 0.f;
            for (int i = 0; i < shape.key_dim; ++i) {
                float& s = sh[static_cast<size_t>(i) * shape.value_dim + j];
                s *= decay[h];
                mem = std::fma(s, kk[i], mem);
            }
            const size_t pos = static_cast<size_t>(h) * shape.value_dim + j;
            const float delta = beta[h] * (v[pos] - mem);
            float y = 0.f;
            for (int i = 0; i < shape.key_dim; ++i) {
                float& s = sh[static_cast<size_t>(i) * shape.value_dim + j];
                s = std::fma(kk[i], delta, s);
                y = std::fma(s, qh[i], y);
            }
            output[pos] = y;
        }
    }
}
} // namespace qwen4
