#pragma once
#include "gguf_schema.h"
#include <memory>
namespace qwen4 {
struct GgufDeviceReport {
    int device;
    size_t free_before,total_device,allocated;
    StagePlan plan;
};
// Experimental text-only, batch-one, synchronous native GGUF trunk.
// Owns source mappings and all CUDA stages. No implicit model fallback,
// speculative decoding, context extension, or weight quantization.
class GgufModelExecutor {
public:
    GgufModelExecutor(const std::filesystem::path& directory,const std::vector<int>& devices,
                      int context,size_t reserve=1ULL<<30);
    ~GgufModelExecutor();
    GgufModelExecutor(const GgufModelExecutor&)=delete;
    GgufModelExecutor& operator=(const GgufModelExecutor&)=delete;
    std::vector<float> forward(int token);
    const std::vector<GgufDeviceReport>& reports()const;
    int position()const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
