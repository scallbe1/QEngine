#include "../src/qwen4/sparse_forward_shape.h"
#include <cassert>
int main(){
    using namespace qwen4;
    SparseForwardShape s{2048,16,2,256,64,4,128,64,4,512,1e7,1e-6f,1.f,IndexTies::exact_budget};
    s.validate(1048575);
    assert((repeat_selected_rows({0,3,4},2,4,6)==std::vector<int>{0,3,4,0,3,4}));
    bool bad=false;
    try{repeat_selected_rows({0,3,4},2,4,5);}catch(const std::invalid_argument&){bad=true;}
    assert(bad);bad=false;
    try{repeat_selected_rows({0,0},2,4,6);}catch(const std::invalid_argument&){bad=true;}
    assert(bad);bad=false;
    try{s.validate(1048576);}catch(const std::invalid_argument&){bad=true;}
    assert(bad);
}
