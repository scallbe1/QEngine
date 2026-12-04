#include "../src/qwen4/stage_memory.h"
#include <cassert>
int main(){
    using namespace qwen4;
    const auto s=qwen4_gguf_specs();
    const size_t GiB=1ULL<<30;
    auto p=plan_qwen4_gguf(s,{24*GiB,24*GiB,24*GiB,24*GiB},GiB,1048576,false);
    int sparse=0;
    for(auto x:p){
        sparse+=stage_sparse_layers(x);
        assert(stage_scratch_bytes(x,1048576)<x.reserve);
        assert(stage_scratch_bytes(x,4096)<=stage_scratch_bytes(x,1048576));
    }
    assert(sparse==10&&stage_selection_elements(1)==16&&stage_selection_elements(1048576)==16*2051);
}
