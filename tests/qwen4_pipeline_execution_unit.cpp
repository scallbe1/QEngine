#include "../src/qwen4/pipeline_sequence.h"
#include <cassert>
int main(){
    using namespace qwen4;
    PipelineSequence seq(2);
    int calls=0;
    auto stage=[&](int i,int tok,int pos,uint64_t prev,uint64_t older,const std::vector<float>& x){
        assert(tok==42&&pos==0&&prev==248044&&older==248044);
        assert(i==calls++&&x.size()==static_cast<size_t>(i?8192:0));
        return std::vector<float>(i==3?248320:8192,0.f);
    };
    assert(run_pipeline_token(seq,42,4,stage).size()==248320);
    assert(calls==4&&seq.previous==42&&seq.older==248044&&seq.progress.next_position==1);
    bool bad=false;
    try{
        run_pipeline_token(seq,43,4,[&](int i,int,int,uint64_t,uint64_t,const std::vector<float>&){
            if(i==1)throw std::runtime_error("injected pipeline failure");
            return std::vector<float>(8192);
        });
    }catch(const std::runtime_error&){bad=true;}
    assert(bad&&seq.progress.poisoned&&seq.previous==42&&seq.progress.next_position==1);
    bad=false;try{run_pipeline_token(seq,43,4,stage);}catch(const std::logic_error&){bad=true;}assert(bad);
}
