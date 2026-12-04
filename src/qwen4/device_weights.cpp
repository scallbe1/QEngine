#include "device_weights.h"
#include <stdexcept>

namespace qwen4 {
DeviceWeights::DeviceWeights(DeviceBackend& backend, int device, size_t budget)
    : backend_(backend), device_(device), budget_(budget) {
    if (device < 0) throw std::invalid_argument("negative GPU device index");
}

DeviceWeights::~DeviceWeights() {
    for (auto it = allocations_.rbegin(); it != allocations_.rend(); ++it)
        backend_.release(device_, *it);
}

DeviceView DeviceWeights::upload_bf16(const NativeWeights& source, const std::string& name,
                                      const std::vector<long long>& shape,
                                      size_t offset, size_t count) {
    const auto& t = source.bf16(name, shape);
    const size_t elements = t.nbytes / 2;
    if (!count || offset > elements || count > elements - offset)
        throw std::runtime_error("invalid device tensor range: " + name);
    const size_t bytes = count * 2;
    if (bytes > budget_ - used_)
        throw std::runtime_error("GPU weight budget exceeded: " + name);
    void* p = backend_.allocate(device_, bytes);
    if (!p) throw std::runtime_error("GPU allocation returned null: " + name);
    try {
        backend_.upload(device_, p, t.data + 2 * offset, bytes);
        allocations_.push_back(p);
    } catch (...) {
        backend_.release(device_, p);
        throw;
    }
    used_ += bytes;
    return {p, bytes, device_};
}
} // namespace qwen4
