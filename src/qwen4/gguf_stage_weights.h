#pragma once
#include "gguf_schema.h"
#include "device_weights.h"
namespace qwen4 {
std::vector<std::string> stage_tensor_names(const GgufSpecs&,const StagePlan&);
struct GgufStageView {DeviceView device;std::string dtype;};
class GgufStageWeights {
public:
    GgufStageWeights(DeviceBackend&,int device,size_t budget,const GgufWeights&,
                     const GgufSpecs&,const std::vector<std::string>& names,
                     int query_heads=16,int head_dim=256);
    ~GgufStageWeights();
    GgufStageWeights(const GgufStageWeights&)=delete;
    GgufStageWeights& operator=(const GgufStageWeights&)=delete;
    const GgufStageView& view(const std::string&)const;
    const uint16_t* bf16(const std::string&,size_t offset=0,size_t count=1)const;
    const float* f32(const std::string&,size_t offset=0,size_t count=1)const;
    size_t used_bytes()const{return used_;}
private:
    DeviceBackend& backend_;
    int device_;
    size_t used_=0;
    std::vector<void*> allocations_;
    std::map<std::string,GgufStageView> views_;
    void release()noexcept;
};
}
