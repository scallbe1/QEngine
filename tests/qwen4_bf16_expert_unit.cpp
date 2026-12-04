#include "../src/qwen4/bf16_expert_reference.h"
#include <cassert>

int main() {
    using namespace qwen4;
    assert(bf16_to_float(0x3f80) == 1.f);
    assert(bf16_to_float(0xbf80) == -1.f);
    assert(std::signbit(bf16_to_float(0x8000)));
    assert(std::isinf(bf16_to_float(0x7f80)));
    assert(std::isnan(bf16_to_float(0x7fc1)));
    const uint16_t gate[] = {0x3f80, 0, 0, 0x3f80};
    const uint16_t up[] = {0x4000, 0, 0, 0x3f80};
    const uint16_t down[] = {0x3f80, 0x3f80, 0xbf80, 0x3f80};
    const float x[] = {1.f, -1.f};
    const auto y = reference_expert(gate, up, down, x, 2, 2);
    const float a = 2.f / (1.f + std::exp(-1.f));
    const float b = 1.f / (1.f + std::exp(1.f));
    assert(std::fabs(y[0] - (a + b)) < 1e-6f);
    assert(std::fabs(y[1] - (-a + b)) < 1e-6f);
    bool threw = false;
    try { reference_expert(gate, up, down, x, 0, 2); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
}
