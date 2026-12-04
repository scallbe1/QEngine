#include "../src/qwen4/hc_reference.h"
#include <cassert>
int main(){
    using namespace qwen4;
    HcShape s{2,2,1,1e-6f,1.f};
    const uint16_t norm[4]{},down[12]{},up[4]{};
    float residual[]={1,1,1,1},mixed[2]{},inj[2]{},n[4]{},d[3]{},l[1]{},g[4]{};
    const HcWeights w{norm,down,up};const HcScratch t{n,d,l,g};
    hc_read_reference(s,w,t,residual,mixed,inj);
    assert(mixed[0]==0.5f&&mixed[1]==0.5f&&inj[0]==1.f&&inj[1]==1.f);
    const float out[]={2,-1};
    hc_write_reference(s,residual,inj,out);
    assert(residual[0]==3&&residual[1]==0&&residual[2]==3&&residual[3]==0);
    hc_read_reference(s,w,t,residual,mixed,inj);
    assert(mixed[0]==bf16_to_float(bf16_round(0.5f*bf16_to_float(bf16_round(std::sqrt(2.f))))));
    assert(mixed[1]==0);
    bool bad=false;try{hc_read_reference(s,w,t,residual,residual,inj);}
    catch(const std::invalid_argument&){bad=true;}assert(bad);
    HcShape{2048,4,256,1e-6f,1.f}.validate();
}
