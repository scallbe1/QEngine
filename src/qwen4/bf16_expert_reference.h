#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwen4 {
// CPU oracle for row-major original BF16 matrices. No weight conversion or
// intermediate BF16 rounding. Numerical policy: FP32 activations/accumulation.
inline float bf16_to_float(uint16_t bits) {
    const uint32_t expanded = static_cast<uint32_t>(bits) << 16;
    float result;
    static_assert(sizeof(result) == sizeof(expanded));
    std::memcpy(&result, &expanded, sizeof(result));
    return result;
}
inline float silu(float x) {
    return x >= 0.f ? x / (1.f + std::exp(-x)) :
                      x * std::exp(x) / (1.f + std::exp(x));
}
inline void validate_expert_shape(int hidden, int intermediate) {
    if (hidden <= 0 || intermediate <= 0)
        throw std::invalid_argument("invalid expert shape");
}
inline float reference_dot(const uint16_t* w, const float* x, int n) {
    float sum = 0.f;
    for (int j = 0; j < n; ++j)
        sum = std::fma(bf16_to_float(w[j]), x[j], sum);
    return sum;
}
// gate/up: [intermediate, hidden]; down: [hidden, intermediate].
inline std::vector<float> reference_expert(const uint16_t* gate, const uint16_t* up,
                                          const uint16_t* down, const float* x,
                                          int hidden, int intermediate) {
    validate_expert_shape(hidden, intermediate);
    if (!gate || !up || !down || !x) throw std::invalid_argument("null expert buffer");
    std::vector<float> mid(intermediate), out(hidden);
    for (int i = 0; i < intermediate; ++i) {
        const auto offset = static_cast<size_t>(i) * hidden;
        mid[i] = silu(reference_dot(gate + offset, x, hidden)) *
                 reference_dot(up + offset, x, hidden);
    }
    for (int i = 0; i < hidden; ++i)
        out[i] = reference_dot(down + static_cast<size_t>(i) * intermediate,
                               mid.data(), intermediate);
    return out;
}
} // namespace qwen4
