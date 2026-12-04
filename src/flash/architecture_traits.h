#pragma once
#include <cstdint>

// Host-only architecture descriptions. No CUDA headers, weights, or runtime
// dispatch. Qwen4 constants are published text-model dimensions, not a claim
// that the existing Flash-Next kernels can execute that architecture.
namespace flash_arch {
struct FlashNext {
    static constexpr int hidden = 2560, residual_branches = 4, layers = 48;
    static constexpr int experts = 512, routed_topk = 10, intermediate = 640;
    static constexpr int vocab = 248320, q_heads = 24, kv_heads = 2;
    static constexpr int head_dim = 256, rotary_dim = 64;
    static constexpr int linear_k_heads = 16, linear_v_heads = 48;
    static constexpr int linear_k_dim = 128, linear_v_dim = 128;
    static constexpr int residual_rank = 320;
    static constexpr int index_heads = 4, index_dim = 128, index_budget = 2048;
    static constexpr int sparse_layers = 12, native_context = 262144;
};

struct Qwen4 {
    static constexpr int hidden = 2048, residual_branches = 4, layers = 40;
    static constexpr int experts = 256, routed_topk = 8, intermediate = 512;
    static constexpr int vocab = 248320, q_heads = 16, kv_heads = 2;
    static constexpr int head_dim = 256, rotary_dim = 64;
    static constexpr int linear_k_heads = 16, linear_v_heads = 32;
    static constexpr int linear_k_dim = 128, linear_v_dim = 128;
    static constexpr int residual_rank = 256;
    static constexpr int index_heads = 4, index_dim = 128, index_budget = 2048;
    static constexpr int sparse_layers = 10, native_context = 1048576;
    static constexpr int mtp_layers = 1;
};

template <typename Arch>
constexpr int residual_width() {
    return Arch::hidden * Arch::residual_branches;
}

// Both published trunks repeat three DeltaNet layers then one sparse layer.
// This describes trunk layers only, not MTP.
template <typename Arch>
constexpr bool sparse_layer(int layer) {
    return layer >= 0 && layer < Arch::layers && layer % 4 == 3;
}

// Raw K and V payload, excluding indexer, scales, padding, allocator,
// recurrence state, MTP, and scratch. Never use as a complete memory budget.
template <typename Arch>
constexpr std::uint64_t raw_kv_bytes(std::uint64_t tokens, unsigned bytes_per_element) {
    return tokens * Arch::sparse_layers * Arch::kv_heads *
           Arch::head_dim * 2 * bytes_per_element;
}

// Contiguous layer distribution; real placement must account for unequal
// per-layer memory requirements and first/last-stage weights.
// Preconditions: stages > 0, 0 <= stage <= stages.
template <typename Arch>
constexpr int pipeline_boundary(int stage, int stages) {
    return static_cast<int>(static_cast<std::int64_t>(Arch::layers) * stage / stages);
}
} // namespace flash_arch
