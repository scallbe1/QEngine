#include "cuda_backend.h"
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
#include <cstdio>

namespace qwen4 {
namespace {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class DeviceScope {
public:
    explicit DeviceScope(int device) {
        check(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != device) {
            check(cudaSetDevice(device), "cudaSetDevice");
            changed_ = true;
        }
    }
    ~DeviceScope() {
        if (changed_ && cudaSetDevice(previous_) != cudaSuccess)
            std::fprintf(stderr, "qwen4: failed to restore previous CUDA device\n");
    }
private:
    int previous_ = 0;
    bool changed_ = false;
};
} // namespace

void* CudaBackend::allocate(int device, size_t bytes) {
    DeviceScope scope(device);
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "cudaMalloc native weights");
    return p;
}

void CudaBackend::upload(int device, void* destination, const void* source, size_t bytes) {
    DeviceScope scope(device);
    check(cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice), "cudaMemcpy native weights");
    check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize native weights");
}

void CudaBackend::copy_device(int device, void* destination, const void* source, size_t bytes) {
    DeviceScope scope(device);
    // Correctness-first synchronous path. Caller must finish prior work.
    check(cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy native KV");
    check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize native KV");
}

void CudaBackend::release(int device, void* pointer) noexcept {
    if (!pointer) return;
    try {
        DeviceScope scope(device);
        check(cudaFree(pointer), "cudaFree native weights");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4: device cleanup: %s\n", e.what());
    }
}
} // namespace qwen4
