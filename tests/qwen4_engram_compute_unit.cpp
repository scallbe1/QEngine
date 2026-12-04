#include "../src/qwen4/engram_reference.h"
#include <cassert>
int main(){
    using namespace qwen4;
    assert(signed_mod(UINT64_MAX,7)==6);
    assert(signed_mod(0x8000000000000000ULL,7)==6);
    const std::array<uint64_t,3> mult{1,2,4};
    const std::vector<EngramHashHead> heads{{0,16,false},{16,16,true}};
    assert((engram_rows(3,2,1,2,mult,heads,32)==std::vector<uint64_t>{7,31}));
    assert((engram_rows(3,2,9,2,mult,heads,32)==std::vector<uint64_t>{7,31}));
    bool bad=false;
    try{engram_rows(3,2,1,2,mult,heads,31);}catch(const std::invalid_argument&){bad=true;}
    assert(bad);
    EngramShape s{1,1,1,2,2,1e-6f,1.f};
    const uint16_t emb[]={0x3f80},one[]={0x3f80},zero[]={0},cw[]={0x3f80,0};
    float r[]={0},hist[2]{},e[1]{},k[1]{},v[1]{},g[1]{},n[1]{};
    EngramWeights w{zero,one,zero,zero,zero,cw};
    EngramScratch t{e,k,v,g,n};
    const float expected=delta_sigmoid(0.001f);
    engram_reference(s,w,t,emb,r,hist);
    assert(std::fabs(r[0]-expected)<1e-6f&&hist[0]==0.f&&hist[1]>0.99f);
    engram_reference(s,w,t,emb,r,hist);
    assert(std::fabs(r[0]-2*expected)<1e-6f);
    const float old=hist[0];
    engram_reference(s,w,t,emb,r,hist);
    assert(std::fabs(r[0]-(3*expected+silu(old)))<1e-6f);
}
