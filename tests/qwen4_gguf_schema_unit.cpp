#include "../src/qwen4/gguf_schema.h"
#include <cassert>
int main(){
    using namespace qwen4;
    auto s=qwen4_gguf_specs();
    assert(s.size()==912);
    assert(s.at("blk.0.ffn_gate_inp.weight").dtype=="F32");
    assert(s.at("blk.40.nextn.eh_proj.weight").shape==std::vector<long long>({2048,4096}));
    assert(s.at("per_layer_token_embd.weight").bytes()==40960917504ULL);
    size_t total=0;for(const auto& item:s)total+=item.second.bytes();
    const size_t GiB=1ULL<<30;
    auto p=plan_qwen4_gguf(s,{24*GiB,24*GiB,24*GiB,24*GiB},GiB,1048576,true);
    size_t weights=0,kv=0;
    assert(p.front().first==0&&p.back().last==40&&p.back().mtp);
    for(size_t i=0;i<p.size();++i){
        weights+=p[i].weights;kv+=p[i].kv;
        if(i)assert(p[i].first==p[i-1].last);
    }
    assert(kv==22*GiB);
    assert(weights+s.at("per_layer_token_embd.weight").bytes()==total);
    auto trunk=plan_qwen4_gguf(s,{24*GiB,24*GiB,24*GiB,24*GiB},GiB,4096,false);
    for(auto stage:trunk)assert(stage.total()<24*GiB&&!stage.mtp);
}
