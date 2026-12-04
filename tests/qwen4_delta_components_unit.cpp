#include "../src/qwen4/delta_components_reference.h"
#include <cassert>
int main() {
    using namespace qwen4;
    const uint16_t w[]={0x3f80,0x4000,0xbf80,0x3f80};
    const float x[]={2,3};
    float y[2]{};
    delta_projection_reference(w,x,y,2,2);
    assert(y[0]==8&&y[1]==1);
    const uint16_t cw[]={0x3f80,0x3f80,0x3f80,0x3f80};
    float h[]={1,2,3},input[]={4},out[1]{};
    delta_conv_reference(cw,input,h,out,1);
    assert(std::fabs(out[0]-silu(10))<1e-6f&&h[0]==2&&h[1]==3&&h[2]==4);
    input[0]=5;
    delta_conv_reference(cw,input,h,out,1);
    assert(std::fabs(out[0]-silu(14))<1e-6f&&h[0]==3&&h[2]==5);
    float q[]={3,4},k[]={0,0},qo[2]{},ko[2]{};
    delta_qk_reference(q,k,qo,ko,1,2,1e-6f);
    assert(std::fabs(qo[0]-0.6f/std::sqrt(2.f))<1e-6f&&ko[0]==0&&ko[1]==0);
    float a[]={0,100},b[]={0,-100},A[]={-1,-1},dt[]={0,0},decay[2]{},beta[2]{};
    delta_gates_reference(a,b,A,dt,decay,beta,2);
    assert(std::fabs(decay[0]-0.5f)<1e-6f&&beta[0]==0.5f);
    assert(decay[1]<1e-30f&&beta[1]<1e-30f);
}
