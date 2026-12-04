#include "../src/qwen4/rope_index_reference.h"
#include <cassert>
int main(){
    using namespace qwen4;
    RopeSpec s{4,2,0,1e7};
    const float x[]={1,0,3,4};float y[4]{};
    rope_reference(s,x,y);
    assert(y[0]==1&&y[1]==0&&y[2]==3&&y[3]==4);
    s.position=1048575;rope_reference(s,x,y);
    assert(std::fabs(y[0]-std::cos(1048575.0))<1e-6);
    assert(std::fabs(y[1]-std::sin(1048575.0))<1e-6);
    assert(y[2]==3&&y[3]==4);
    assert(bf16_round(1.f)==0x3f80);
    assert(bf16_round(1.f+1.f/256)==0x3f80);
    assert(bf16_round(1.f+3.f/256)==0x3f82);
    assert(bf16_round(-0.f)==0x8000);
    const uint16_t raw[]={0x3f80,0,0x4040,0},w[]={0,0};
    uint16_t key[2]{};
    s={2,2,0,1e7};
    index_key_reference(s,raw,w,key,2,1e-6f,1.f);
    assert(key[0]==bf16_round(std::sqrt(2.f))&&key[1]==0);
    const float q[]={2,0};float z[2]{};
    index_query_reference(s,q,w,z,1e-6f,1.f);
    assert(std::fabs(z[0]-std::sqrt(2.f))<1e-6f&&z[1]==0);
    bool bad=false;s.position=1;
    try{index_key_reference(s,raw,w,key,2,1e-6f,1.f);}
    catch(const std::invalid_argument&){bad=true;}
    assert(bad);
}
