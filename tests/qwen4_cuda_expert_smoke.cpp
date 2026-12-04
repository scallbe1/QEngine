#include "../src/qwen4/bf16_expert.h"
#include "../src/qwen4/bf16_expert_reference.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <stdexcept>

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template <typename T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& src) {
        check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};
static void run(int h, int m) {
    const size_t n = static_cast<size_t>(h) * m;
    const uint16_t pattern[] = {0x3d80, 0xbd80, 0x3e00, 0xbe00, 0};
    std::vector<uint16_t> gate(n), up(n), down(n);
    std::vector<float> input(h), result(h);
    for (size_t i = 0; i < n; ++i) {
        gate[i] = pattern[(i * 7 + i / 13) % 5];
        up[i] = pattern[(i * 3 + i / 17) % 5];
        down[i] = pattern[(i + i / 23) % 5];
    }
    for (int i = 0; i < h; ++i) input[i] = (i % 11 - 5) * 0.0625f;
    const auto expected = qwen4::reference_expert(gate.data(), up.data(), down.data(), input.data(), h, m);
    Buffer<uint16_t> g(n), u(n), d(n);
    Buffer<float> x(h), scratch(m), out(h);
    g.upload(gate); u.upload(up); d.upload(down); x.upload(input);
    qwen4::bf16_expert_forward(g.data, u.data, d.data, x.data, scratch.data, out.data, h, m, nullptr);
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result.data(), out.data, h * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < h; ++i) {
        const float tolerance = 0.0001f + 0.0001f * std::fabs(expected[i]);
        if (!std::isfinite(result[i]) || std::fabs(result[i] - expected[i]) > tolerance)
            throw std::runtime_error("BF16 expert output mismatch");
    }
}
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    for (int i = 0; i < count; ++i) {
        check(cudaSetDevice(i));
        run(17, 13);
        run(2048, 512);
        std::printf("GPU %d: BF16 expert numerical smoke passed\n", i);
    }
}
