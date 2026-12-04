#pragma once
#include "bf16_expert_reference.h"
#include <algorithm>
#include <numeric>

namespace qwen4 {
enum class RoutingPolicy { normalized_topk, full_softmax };
struct RoutedExpert { int id; float weight; };

// Deterministic CPU reference, not a claim of checkpoint-specific routing.
// Scores are pre-softmax logits. Ties select the lower expert ID.
inline std::vector<RoutedExpert> route_logits(const std::vector<float>& logits,
                                              int topk, RoutingPolicy policy) {
    if (topk <= 0 || static_cast<size_t>(topk) > logits.size())
        throw std::invalid_argument("invalid routed top-k");
    if (policy != RoutingPolicy::normalized_topk && policy != RoutingPolicy::full_softmax)
        throw std::invalid_argument("unknown routing policy");
    for (float x : logits)
        if (!std::isfinite(x)) throw std::invalid_argument("non-finite router logit");
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + topk, ids.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    const double maximum = logits[ids.front()];
    double denominator = 0.0;
    if (policy == RoutingPolicy::normalized_topk) {
        for (int i = 0; i < topk; ++i)
            denominator += std::exp(static_cast<double>(logits[ids[i]]) - maximum);
    } else {
        for (float x : logits) denominator += std::exp(static_cast<double>(x) - maximum);
    }
    std::vector<RoutedExpert> out;
    out.reserve(topk);
    for (int i = 0; i < topk; ++i)
        out.push_back({ids[i], static_cast<float>(
            std::exp(static_cast<double>(logits[ids[i]]) - maximum) / denominator)});
    return out;
}

// Router matrix is BF16 [experts, hidden]; no bias is assumed by this primitive.
inline std::vector<RoutedExpert> reference_route(const uint16_t* router, const float* input,
                                                  int experts, int hidden, int topk,
                                                  RoutingPolicy policy) {
    if (!router || !input || experts <= 0 || hidden <= 0)
        throw std::invalid_argument("invalid router input");
    std::vector<float> logits(experts);
    for (int i = 0; i < experts; ++i)
        logits[i] = reference_dot(router + static_cast<size_t>(i) * hidden, input, hidden);
    return route_logits(logits, topk, policy);
}

inline float shared_gate_sigmoid(float logit) {
    if (!std::isfinite(logit)) throw std::invalid_argument("non-finite shared gate");
    const float e = std::exp(-std::fabs(logit));
    return logit >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
}
} // namespace qwen4
