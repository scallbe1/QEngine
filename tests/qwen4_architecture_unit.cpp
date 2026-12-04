#include "../src/flash/architecture_traits.h"
#include <cassert>
using flash_arch::FlashNext;
using flash_arch::Qwen4;

static_assert(FlashNext::hidden == 2560 && FlashNext::layers == 48);
static_assert(FlashNext::experts == 512 && FlashNext::routed_topk == 10);
static_assert(FlashNext::intermediate == 640 && FlashNext::vocab == 248320);
static_assert(FlashNext::q_heads == 24 && FlashNext::kv_heads == 2);
static_assert(FlashNext::head_dim == 256 && FlashNext::rotary_dim == 64);
static_assert(FlashNext::linear_k_heads == 16 && FlashNext::linear_v_heads == 48);
static_assert(FlashNext::linear_k_dim == 128 && FlashNext::linear_v_dim == 128);
static_assert(FlashNext::residual_rank == 320 && FlashNext::residual_branches == 4);
static_assert(FlashNext::index_heads == 4 && FlashNext::index_dim == 128);
static_assert(FlashNext::index_budget == 2048 && FlashNext::native_context == 262144);
static_assert(flash_arch::residual_width<FlashNext>() == 10240);
static_assert(flash_arch::residual_width<Qwen4>() == 8192);
static_assert(Qwen4::layers == 40 && Qwen4::experts == 256 && Qwen4::routed_topk == 8);
static_assert(Qwen4::mtp_layers == 1 && Qwen4::native_context == 1048576);
static_assert(flash_arch::raw_kv_bytes<Qwen4>(Qwen4::native_context, 2) == 20ULL * (1ULL << 30));
static_assert(flash_arch::raw_kv_bytes<Qwen4>(Qwen4::native_context, 1) == 10ULL * (1ULL << 30));
static_assert(flash_arch::pipeline_boundary<Qwen4>(4, 4) == 40);

template <typename Arch>
void check_schedule() {
    int count = 0;
    assert(!flash_arch::sparse_layer<Arch>(-1));
    assert(!flash_arch::sparse_layer<Arch>(Arch::layers));
    for (int stage = 0; stage < 4; ++stage) {
        int start = flash_arch::pipeline_boundary<Arch>(stage, 4);
        int end = flash_arch::pipeline_boundary<Arch>(stage + 1, 4);
        assert(end > start);
        for (int layer = start; layer < end; ++layer)
            count += flash_arch::sparse_layer<Arch>(layer);
    }
    assert(count == Arch::sparse_layers);
}

int main() {
    check_schedule<FlashNext>();
    check_schedule<Qwen4>();
    for (int stage = 0; stage < 4; ++stage)
        assert(flash_arch::pipeline_boundary<Qwen4>(stage + 1, 4) -
               flash_arch::pipeline_boundary<Qwen4>(stage, 4) == 10);
}
