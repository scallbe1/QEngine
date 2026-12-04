#pragma once
#include "gguf_schema.h"
#include <memory>
namespace qwen4 {
// Correctness-first, one sequence, single-token contiguous trunk stage.
// First stage receives a token; other stages receive the prior residual.
// Last stage returns full vocabulary logits, others return FP32 residual.
// No MTP, batching, eviction, or rollback. Source mapping must outlive stage.
class GgufStageExecutor {
public:
    GgufStageExecutor(const GgufWeights&,const GgufConfig&,StagePlan,int device,
                      int context,size_t capacity);
    ~GgufStageExecutor();
    GgufStageExecutor(const GgufStageExecutor&)=delete;
    GgufStageExecutor& operator=(const GgufStageExecutor&)=delete;
    std::vector<float> forward(int token,int position,uint64_t previous,uint64_t older,
                               const std::vector<float>& input={});
    size_t allocated_bytes()const;
    int device()const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
