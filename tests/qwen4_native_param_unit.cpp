#include "../src/qwen4/hc_reference.h"
#include "../src/qwen4/delta_forward_reference.h"
#include "../src/qwen4/engram_reference.h"
#include <cassert>
int main(){
    using namespace qwen4;
    const float fw[]={1.0001f,2.0001f,3.f,4.f},x[]={1.f,2.f};
    float y[2];
    delta_projection_reference(fw,x,y,2,2);
    assert(y[0]>5.0002f&&y[0]<5.0004f&&y[1]==11.f);
    const uint16_t bw[]={0x3f80,0x4000};
    assert(NativeParam(bw)[1]==2.f&&NativeParam(fw)[0]==fw[0]);
    const float norms[]={1.0001f,1.0001f};
    const uint16_t down[2]{},up[2]{};
    float residual[]={1,1},mixed[2]{},n[2]{},d[1]{},l[1]{},g[2]{};
    hc_read_reference({2,1,1,1e-6f,0.f,false},{norms,down,up},{n,d,l,g},residual,mixed,nullptr,false);
    assert(mixed[0]>0.5f&&mixed[0]<0.5001f);
    float hist[3]{},out[1]{};
    const float conv[]={0,0,0,1.0001f};
    delta_conv_reference(conv,x,hist,out,1);
    assert(out[0]>silu(1.f)&&hist[2]==1.f);
    const float pre[]={1.0001f,1.0001f};
    float normalized[2];
    index_norm_reference(x,pre,normalized,2,1e-6f,0.f);
    assert(normalized[0]>0.63245f);
}
