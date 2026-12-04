#include "../src/qwen4/selected_attention_reference.h"
#include <cassert>
int main(){
    using namespace qwen4;
    assert(kv16_float(0x3c00,Kv16::fp16)==1.f);
    assert(kv16_float(0xbc00,Kv16::fp16)==-1.f);
    assert(kv16_float(1,Kv16::fp16)==std::ldexp(1.f,-24));
    assert(std::signbit(kv16_float(0x8000,Kv16::fp16)));
    assert(std::isinf(kv16_float(0x7c00,Kv16::fp16)));
    AttentionShape s{2,1,1,4,2,2};
    const float q[]={1000.f,-1000.f};
    const uint16_t k[]={0x3c00,0,0x4000,0x7c00};
    const uint16_t v[]={0x4200,0,0x4500,0x7c00};
    int ids[]={0,2,0,2};
    float out[2]{};
    selected_attention_reference(s,Kv16::fp16,q,k,v,ids,out,1.f);
    assert(out[0]==5.f&&out[1]==3.f);
    const float zero[]={0,0};
    selected_attention_reference(s,Kv16::fp16,zero,k,v,ids,out,1.f);
    assert(out[0]==4.f&&out[1]==4.f);
    const uint16_t kb[]={0x3f80,0,0x4000,0x7f80};
    const uint16_t vb[]={0x4040,0,0x40a0,0x7f80};
    selected_attention_reference(s,Kv16::bf16,q,kb,vb,ids,out,1.f);
    assert(out[0]==5.f&&out[1]==3.f);
    bool bad=false;ids[3]=3;
    try{selected_attention_reference(s,Kv16::fp16,q,k,v,ids,out,1.f);}
    catch(const std::invalid_argument&){bad=true;}
    assert(bad&&out[0]==5.f&&out[1]==3.f);
    bad=false;ids[3]=0;
    try{selected_attention_reference(s,Kv16::fp16,q,k,v,ids,out,1.f);}
    catch(const std::invalid_argument&){bad=true;}
    assert(bad);
    AttentionShape{16,2,256,1048576,2048,1048575}.validate();
}
