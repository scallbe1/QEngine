#pragma once
#include "device_weights.h"

namespace qwen4 {
class CudaBackend final : public DeviceBackend {
public:
    void* allocate(int device, size_t bytes) override;
    void upload(int device, void* destination, const void* source, size_t bytes) override;
    void copy_device(int device, void* destination, const void* source, size_t bytes) override;
    void release(int device, void* pointer) noexcept override;
};
} // namespace qwen4
