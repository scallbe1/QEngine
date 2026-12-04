#pragma once
#include "../safetensors.h"
#include <filesystem>
#include <initializer_list>
#include <memory>

namespace qwen4 {
// Owns read-only mappings. Views remain valid for this object's lifetime.
// No implicit quantization, dequantization, transposition, or device copies.
class NativeWeights {
public:
    explicit NativeWeights(const std::filesystem::path& directory);
    NativeWeights(const NativeWeights&) = delete;
    NativeWeights& operator=(const NativeWeights&) = delete;
    const TensorInfo& get(const std::string& name, const std::string& dtype,
                          const std::vector<long long>& shape) const;
    const TensorInfo& bf16(const std::string& name,
                           const std::vector<long long>& shape) const {
        return get(name, "BF16", shape);
    }
    bool has(const std::string& name) const { return weights_.has(name); }
    size_t mapped_bytes() const { return weights_.mapped_bytes(); }

    // Copy a range of original BF16 elements to caller-owned host memory.
    // Use byte copies so NaNs, signed zeros, etc. retain original bit patterns.
    void copy_bf16(const std::string& name, const std::vector<long long>& shape,
                   size_t offset, size_t count, void* destination) const;
private:
    SafeTensors weights_;
};
} // namespace qwen4
