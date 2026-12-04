#include "../src/qwen4/device_weights.h"
#include <array>
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <unistd.h>

using namespace qwen4;
namespace fs = std::filesystem;
struct Mock : DeviceBackend {
    std::unordered_map<void*, int> active;
    bool fail_allocate = false, fail_upload = false;
    void* allocate(int device, size_t bytes) override {
        if (fail_allocate) throw std::runtime_error("allocation failed");
        auto* p = new unsigned char[bytes];
        active.emplace(p, device);
        return p;
    }
    void upload(int device, void* destination, const void* source, size_t bytes) override {
        assert(active.at(destination) == device);
        if (fail_upload) throw std::runtime_error("copy failed");
        std::memcpy(destination, source, bytes);
    }
    void release(int device, void* p) noexcept override {
        assert(active.at(p) == device);
        active.erase(p);
        delete[] static_cast<unsigned char*>(p);
    }
};

struct Fixture {
    fs::path dir;
    const std::array<unsigned char, 8> raw{0x00,0x80,0x80,0x3f,0xc1,0x7f,0x80,0xff};
    Fixture() {
        char pattern[] = "/tmp/qwen4-device-XXXXXX";
        auto* p = mkdtemp(pattern);
        if (!p) throw std::runtime_error("mkdtemp failed");
        dir = p;
        std::ofstream(dir / "config.json") << R"({"model_type":"qwen4_moe"})";
        std::ofstream file(dir / "model.safetensors", std::ios::binary);
        const std::string header = R"({"weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}})";
        const uint64_t len = header.size();
        file.write(reinterpret_cast<const char*>(&len), sizeof(len));
        file.write(header.data(), header.size());
        file.write(reinterpret_cast<const char*>(raw.data()), raw.size());
    }
    ~Fixture() { fs::remove_all(dir); }
};

template <typename F> void rejects(F action) {
    bool failed = false;
    try { action(); } catch (const std::runtime_error&) { failed = true; }
    assert(failed);
}

int main() {
    Fixture f;
    NativeWeights source(f.dir);
    Mock backend;
    {
        DeviceWeights a(backend, 0, 8), b(backend, 1, 4);
        auto first = a.upload_bf16(source, "weight", {4}, 1, 2);
        assert(first.device == 0 && first.bytes == 4 && a.used_bytes() == 4);
        assert(std::memcmp(first.data, f.raw.data() + 2, 4) == 0);
        auto second = b.upload_bf16(source, "weight", {4}, 0, 2);
        assert(second.device == 1 && b.used_bytes() == 4);
        rejects([&]{ b.upload_bf16(source, "weight", {4}, 0, 1); });
        rejects([&]{ a.upload_bf16(source, "weight", {4}, 4, 1); });
        rejects([&]{ a.upload_bf16(source, "weight", {4}, 0, 0); });
        rejects([&]{ a.upload_bf16(source, "weight", {2,2}, 0, 1); });
        backend.fail_allocate = true;
        rejects([&]{ a.upload_bf16(source, "weight", {4}, 0, 2); });
        backend.fail_allocate = false;
        backend.fail_upload = true;
        rejects([&]{ a.upload_bf16(source, "weight", {4}, 0, 2); });
        assert(a.used_bytes() == 4 && backend.active.size() == 2);
        backend.fail_upload = false;
        auto third = a.upload_bf16(source, "weight", {4}, 2, 2);
        assert(std::memcmp(third.data, f.raw.data() + 4, 4) == 0);
        assert(a.used_bytes() == 8 && backend.active.size() == 3);
    }
    assert(backend.active.empty());
}
