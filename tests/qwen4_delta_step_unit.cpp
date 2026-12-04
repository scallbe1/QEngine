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
}
