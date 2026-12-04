#pragma once
#include "native_weights.h"
#include <vector>
#include <stdexcept>

namespace qwen4 {
// Backend must outlive its arena. Transfers are synchronous, and release
// must not throw. The arena is single-owner and not thread-safe.
class DeviceBackend {
public:
    virtual ~DeviceBackend() = default;
    virtual void* allocate(int device, size_t bytes) = 0;
    virtual void upload(int device, void* destination, const void* source, size_t bytes) = 0;
    // Synchronous same-device copy, optional for weight-only backends.
    virtual void copy_device(int, void*, const void*, size_t) {
        throw std::runtime_error("device copy not supported");
    }
    virtual void release(int device, void* pointer) noexcept = 0;
};

struct DeviceView {
    const void* data;
    size_t bytes;
    int device;
};

class DeviceWeights {
public:
    DeviceWeights(DeviceBackend& backend, int device, size_t budget);
    ~DeviceWeights();
    DeviceWeights(const DeviceWeights&) = delete;
    DeviceWeights& operator=(const DeviceWeights&) = delete;
    DeviceView upload_bf16(const NativeWeights& source, const std::string& name,
                           const std::vector<long long>& shape, size_t offset, size_t count);
    size_t used_bytes() const { return used_; }
    size_t budget_bytes() const { return budget_; }
private:
    DeviceBackend& backend_;
    int device_;
    size_t budget_, used_ = 0;
    std::vector<void*> allocations_;
};
} // namespace qwen4
