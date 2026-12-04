#pragma once
#include "../dsv4/gguf_reader.h"
#include "../safetensors.h"
#include <filesystem>
namespace qwen4 {
// One complete split set, not a directory containing a separate MTP or
// vision model. Mapped views are valid until the object is destroyed.
class GgufWeights {
public:
    explicit GgufWeights(const std::filesystem::path& directory);
    GgufWeights(const GgufWeights&)=delete;
    GgufWeights& operator=(const GgufWeights&)=delete;
    TensorInfo get(const std::string& name,const std::string& dtype,
                   const std::vector<long long>& logical_shape) const;
    const dsv4::GgufModel& model() const{return model_;}
    size_t payload_bytes() const{return payload_bytes_;}
private:
    dsv4::GgufModel model_;
    size_t payload_bytes_=0;
};
}
