#include "../src/qwen4/moe_routing_reference.h"
#include <cassert>
#include <limits>

int main() {
    using namespace qwen4;
    auto r = route_logits({10000.f, 9999.f, 10000.f, -10000.f}, 2,
                          RoutingPolicy::normalized_topk);
    assert(r[0].id == 0 && r[1].id == 2);
    assert(r[0].weight == 0.5f && r[1].weight == 0.5f);
    r = route_logits({0.f, 0.f, 0.f, 0.f}, 2, RoutingPolicy::full_softmax);
    assert(r[0].id == 0 && r[1].id == 1 && r[0].weight == 0.25f);
    std::vector<float> logits(256, -2.f);
    for (int i = 0; i < 8; ++i) logits[i * 17] = 3.f;
    r = route_logits(logits, 8, RoutingPolicy::normalized_topk);
    for (int i = 0; i < 8; ++i)
        assert(r[i].id == i * 17 && r[i].weight == 0.125f);
    const uint16_t router[] = {0x3f80, 0, 0, 0x4000, 0xbf80, 0};
    const float input[] = {1.f, 1.f};
    r = reference_route(router, input, 3, 2, 2, RoutingPolicy::normalized_topk);
    assert(r[0].id == 1 && r[1].id == 0);
    assert(std::fabs(r[0].weight - 1.f/(1.f+std::exp(-1.f))) < 1e-6f);
    assert(shared_gate_sigmoid(0.f) == 0.5f);
    assert(shared_gate_sigmoid(100.f) == 1.f);
    assert(shared_gate_sigmoid(-100.f) < 1e-30f);
    bool invalid = false;
    try { route_logits({0.f}, 2, RoutingPolicy::normalized_topk); }
    catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
    invalid = false;
    try { route_logits({std::numeric_limits<float>::infinity()}, 1, RoutingPolicy::full_softmax); }
    catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
}
