#include "../src/qwen4/moe_parity_probe.h"
#include <cassert>
int main(){
    using namespace qwen4;
    assert(probe_bf16_round(1.f)==1.f);
    assert(probe_bf16_round(1.f+1.f/256)==1.f);
    assert(probe_bf16_round(1.f+3.f/256)==1.f+1.f/64);
    assert(probe_bf16_round(-1.f-1.f/256)==-1.f);
    const uint16_t g[]={0x3f80},u[]={0x3f80},d[]={0x3f80};
    const std::vector<float> x{1.f+1.f/256};
    const auto a=probe_expert(g,u,d,x,1,false),b=probe_expert(g,u,d,x,1,true);
    assert(a[0]!=b[0]);
    assert(b[0]==probe_bf16_round(silu(1.f)));
    assert(probe_relative_l2({1.f,2.f},{1.f,2.f})==0.);
    assert(probe_relative_l2({1.f,2.f},{2.f,4.f})==1.);
}
