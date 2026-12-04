#include "../src/qwen4/cuda_backend.h"
#include <cuda_runtime_api.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::fprintf(stderr, "No available CUDA device\n");
        return 77;
    }
    qwen4::CudaBackend backend;
    const std::array<unsigned char,8> raw{0x00,0x80,0x80,0x3f,0xc1,0x7f,0x80,0xff};
    int original = -1;
    if (cudaGetDevice(&original) != cudaSuccess) return 1;
    for (int device = 0; device < devices; ++device) {
        auto* p = backend.allocate(device, raw.size());
        try {
            backend.upload(device, p, raw.data(), raw.size());
            int current = -1;
            if (cudaGetDevice(&current) != cudaSuccess || current != original)
                throw std::runtime_error("current device not restored");
            std::array<unsigned char,8> copied{};
            if (cudaSetDevice(device) != cudaSuccess ||
                cudaMemcpy(copied.data(), p, copied.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaSetDevice(original) != cudaSuccess || copied != raw)
                throw std::runtime_error("native BF16 byte round trip failed");
        } catch (...) {
            backend.release(device, p);
            throw;
        }
        backend.release(device, p);
        std::printf("GPU %d: byte-preserving transfer passed\n", device);
    }
}
