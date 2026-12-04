#include "../src/qwen4/delta_step_reference.h"
#include <cassert>
#include <array>

int main() {
    using namespace qwen4;
    // Shared key head; each value head owns separate state.
    DeltaShape shape{1,2,2,1};
    float q[]{1,0}, k[]{1,0}, v[]{2,4}, decay[]{1,1}, beta[]{0.5f,1};
    float state[]{0,0,0,0}, output[2]{};
    delta_step_reference(shape,q,k,v,decay,beta,state,output);
    assert(output[0]==1 && output[1]==4);
    assert(state[0]==1 && state[1]==0 && state[2]==4 && state[3]==0);
    v[0]=3; v[1]=2; decay[0]=0.5f; beta[1]=0;
    delta_step_reference(shape,q,k,v,decay,beta,state,output);
    assert(output[0]==1.75f && output[1]==4);
    decay[0]=0; beta[0]=0;
    delta_step_reference(shape,q,k,v,decay,beta,state,output);
    assert(output[0]==0 && output[1]==4);
    bool threw=false;
    beta[1]=2;
    try { delta_step_reference(shape,q,k,v,decay,beta,state,output); }
    catch (const std::invalid_argument&) { threw=true; }
    assert(threw && state[2]==4);
    threw=false;
    try { DeltaShape{2,3,128,128}.validate(); }
    catch (const std::invalid_argument&) { threw=true; }
    assert(threw);
    DeltaShape{16,32,128,128}.validate();
    // Distinct Q/K heads make incorrect broadcast ordering visible.
    // The cyclic layout repeats the complete key-head axis.
    const float q2[]={1,0,0,-1},k2[]={1,0,0,1};
    const float v2[]={1,2,3,4},d2[]={1,1,1,1},b2[]={1,1,1,1};
    float grouped_state[8]{},cyclic_state[8]{},grouped_out[4]{},cyclic_out[4]{};
    DeltaShape grouped{2,4,2,1},cyclic{2,4,2,1,DeltaHeadLayout::cyclic};
    delta_step_reference(grouped,q2,k2,v2,d2,b2,grouped_state,grouped_out);
    delta_step_reference(cyclic,q2,k2,v2,d2,b2,cyclic_state,cyclic_out);
    assert(grouped_out[0]==1&&grouped_out[1]==2&&grouped_out[2]==-3&&grouped_out[3]==-4);
    assert(cyclic_out[0]==1&&cyclic_out[1]==-2&&cyclic_out[2]==3&&cyclic_out[3]==-4);
    assert(cyclic_state[2]==0&&cyclic_state[3]==2&&cyclic_state[4]==3&&cyclic_state[5]==0);
    for(int i=0;i<32;++i)assert((DeltaShape{16,32,128,128,DeltaHeadLayout::cyclic}.key_head(i)==i%16));
}
