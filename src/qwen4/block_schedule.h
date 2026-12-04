#pragma once
#include <stdexcept>
namespace qwen4 {
// Caller initializes all per-layer states before starting at position zero.
// A failed forward may have committed some buffers; do not retry until
// caller restores every affected buffer AND this progress record.
struct BlockProgress {
    int next_position=0;
    bool poisoned=false;
    void require(int position) const {
        if(poisoned||position!=next_position||position<0||position>=1048576)
            throw std::logic_error("invalid or poisoned transformer block state");
    }
};
template<typename Read,typename Mix,typename Write,typename Moe,typename Finish>
void run_block_schedule(BlockProgress& progress,int position,Read read,Mix mix,
                        Write write,Moe moe,Finish finish){
    progress.require(position);
    progress.poisoned=true;
    read(0);mix();write();
    read(1);moe();write();
    finish();
    ++progress.next_position;
    progress.poisoned=false;
}
}
