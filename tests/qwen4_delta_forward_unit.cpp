#include "../src/qwen4/delta_forward_reference.h"
#include <cassert>

int main() {
    using namespace qwen4;
    DeltaForwardShape s{1,{1,1,1,1}};
    const uint16_t one[]={0x3f80},zero[]={0},qkv[]={0x3f80,0x3f80,0x3f80};
    const uint16_t conv[]={0,0,0,0x3f80,0,0,0,0x3f80,0,0,0,0x3f80};
    const float A[]={0},dt[]={0},input[]={1};
    float hist[9]{},state[1]{},out[1]{};
    float p[3]{},c[3]{},a[1]{},b[1]{},z[1]{},q[1]{},k[1]{},d[1]{},beta[1]{},r[1]{},g[1]{};
    DeltaForwardWeights w{qkv,conv,zero,zero,zero,one,one,A,dt};
    DeltaForwardScratch t{p,c,a,b,z,q,k,d,beta,r,g};
    constexpr float eps=1e-6f;
    const float v=silu(1.f), nk=v/std::sqrt(v*v+eps);
    float expected_state=0.f;
    for(int i=0;i<3;++i) {
        expected_state+=nk*0.5f*(v-nk*expected_state);
        delta_forward_reference(s,w,t,input,hist,state,out,eps);
        const float rec=expected_state*nk;
        assert(std::fabs(state[0]-expected_state)<1e-6f);
        assert(std::fabs(out[0]-0.5f*rec/std::sqrt(rec*rec+eps))<1e-6f);
        assert(hist[6]==1.f);
    }
    bool threw=false;
    try { delta_forward_reference(s,w,t,input,hist,state,state,eps); }
    catch(const std::invalid_argument&) { threw=true; }
    assert(threw);
}
