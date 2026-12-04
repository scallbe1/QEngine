#include "../src/qwen4/block_schedule.h"
#include <cassert>
#include <vector>
int main(){
    using namespace qwen4;
    BlockProgress p;
    std::vector<int> order;
    auto read=[&](int i){order.push_back(i?3:0);};
    auto mix=[&]{order.push_back(1);};
    auto write=[&]{order.push_back(2);};
    auto moe=[&]{order.push_back(4);};
    auto finish=[&]{order.push_back(5);};
    run_block_schedule(p,0,read,mix,write,moe,finish);
    assert((order==std::vector<int>{0,1,2,3,4,2,5}));
    assert(p.next_position==1&&!p.poisoned);
    bool bad=false;
    try{run_block_schedule(p,0,read,mix,write,moe,finish);}catch(const std::logic_error&){bad=true;}
    assert(bad&&!p.poisoned&&order.size()==7);
    bad=false;
    try{run_block_schedule(p,1,read,mix,write,[]{throw std::runtime_error("injected failure");},finish);}
    catch(const std::runtime_error&){bad=true;}
    assert(bad&&p.poisoned&&p.next_position==1);
    bad=false;
    try{run_block_schedule(p,1,read,mix,write,moe,finish);}catch(const std::logic_error&){bad=true;}
    assert(bad);
    BlockProgress end{1048575,false};
    run_block_schedule(end,1048575,read,mix,write,moe,finish);
    assert(end.next_position==1048576);
}
