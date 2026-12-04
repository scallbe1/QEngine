#pragma once
#include "device_weights.h"
#include <map>
namespace qwen4 {
struct BindingRole {
    std::string tensor,layout;
    std::vector<long long> shape;
    size_t bytes;
};
class RuntimeBindings {
public:
    RuntimeBindings(const NativeWeights& source,const std::filesystem::path& manifest);
    const BindingRole& role(const std::string& name) const;
    const std::map<std::string,BindingRole>& roles() const{return roles_;}
    const NativeWeights& source() const{return source_;}
private:
    const NativeWeights& source_;
    std::map<std::string,BindingRole> roles_;
};
struct BindingSpan {std::string role;size_t offset,count;};
enum class BindingTransform {copy_bf16,widen_fp32,negative_exp_fp32};
struct StageRequest {
    std::string output;
    std::vector<BindingSpan> spans;
    BindingTransform transform=BindingTransform::copy_bf16;
};
// Logical output names and ranges, with explicit head dimensions.
std::vector<StageRequest> stage_requests(const RuntimeBindings&,const std::vector<std::string>& roles,
                                         int query_heads,int head_dim,int index_heads,int index_dim);
// Owns all staged allocations; backend outlives this object.
// Source ranges are BF16 elements. No implicit quantization.
class StagedBindings {
public:
    StagedBindings(DeviceBackend&,int device,size_t budget,const RuntimeBindings&,
                   const std::vector<StageRequest>&);
    ~StagedBindings();
    StagedBindings(const StagedBindings&)=delete;
    StagedBindings& operator=(const StagedBindings&)=delete;
    DeviceView view(const std::string&) const;
    size_t used_bytes() const{return used_;}
private:
    DeviceBackend& backend_;
    int device_;
    size_t used_=0;
    std::map<std::string,DeviceView> outputs_;
    std::vector<void*> allocations_;
    void release() noexcept;
};
}
