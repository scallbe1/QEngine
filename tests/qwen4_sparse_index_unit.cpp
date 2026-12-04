#include "../src/qwen4/sparse_index_reference.h"
#include <cassert>

int main(){
    using namespace qwen4;
    IndexShape s{2,1,4,2,14};
    const float q[]={2,-1};
    const uint16_t keys[]={0x3f80,0xbf80,0x4000};
    const auto scores=index_scores_reference(s,q,keys);
    assert((scores==std::vector<float>{2,1,4}));
    assert((index_select(s,scores,IndexTies::exact_budget)==
        std::vector<int>{0,1,2,3,8,9,10,11,12,13,14}));
    assert((index_select(s,{2,2,2},IndexTies::exact_budget)==
        std::vector<int>{0,1,2,3,4,5,6,7,12,13,14}));
    assert(index_select(s,{2,2,2},IndexTies::include_threshold_ties).size()==15);
    s.position=2;
    assert(index_scores_reference(s,q,nullptr).empty());
    assert((index_select(s,{},IndexTies::exact_budget)==std::vector<int>{0,1,2}));
    s.position=7;
    assert(index_select(s,{0,0},IndexTies::exact_budget).size()==8);
    bool bad=false;
    try{index_select(s,{0,std::numeric_limits<float>::quiet_NaN()},IndexTies::exact_budget);}
    catch(const std::invalid_argument&){bad=true;}
    assert(bad);
    s={4,128,4,512,1048575};
    std::vector<float> million(s.complete_blocks(),0.f);
    million.back()=1.f;
    const auto selected=index_select(s,million,IndexTies::exact_budget);
    assert(selected.size()==2048&&selected.front()==0&&selected.back()==1048575);
    assert(index_select(s,million,IndexTies::include_threshold_ties).size()==1048576);
}
