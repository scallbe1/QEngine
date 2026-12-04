#include "../src/qwen4/native_weights.h"
#include <array>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using qwen4::NativeWeights;

struct Fixture {
    fs::path dir;
    Fixture() {
        char pattern[] = "/tmp/qwen4-native-XXXXXX";
        const char* path = mkdtemp(pattern);
        if (!path) throw std::runtime_error("mkdtemp failed");
        dir = path;
        write("config.json", R"({"model_type":"qwen4_moe"})");
    }
    ~Fixture() { fs::remove_all(dir); }
    void write(const std::string& name, const std::string& body) {
        std::ofstream f(dir / name, std::ios::binary);
        f << body;
    }
    void shard(const std::string& name, const std::string& header,
               const std::array<unsigned char, 8>& data) {
        std::ofstream f(dir / name, std::ios::binary);
        uint64_t n = header.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(header.data(), header.size());
        f.write(reinterpret_cast<const char*>(data.data()), data.size());
    }
};
template <class Fn> void rejects(Fn fn) {
    bool failed = false;
    try { fn(); } catch (const std::runtime_error&) { failed = true; }
    assert(failed);
}

int main() {
    Fixture f;
    const std::array<unsigned char, 8> raw{0x00,0x80,0x80,0x3f,0xc1,0x7f,0x80,0xff};
    f.shard("a.safetensors", R"({"model.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})", raw);
    f.shard("b.safetensors", R"({"mtp.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", raw);
    f.write("model.safetensors.index.json",
        R"({"weight_map":{"model.weight":"a.safetensors","mtp.weight":"b.safetensors"}})");
    NativeWeights weights(f.dir);
    assert(weights.has("model.weight") && weights.has("mtp.weight"));
    assert(!weights.has("unknown"));
    const auto& t = weights.bf16("model.weight", {2,2});
    assert(t.nbytes == raw.size());
    std::array<unsigned char,8> copied{};
    weights.copy_bf16("model.weight", {2,2}, 0, 4, copied.data());
    assert(copied == raw);
    weights.copy_bf16("model.weight", {2,2}, 2, 2, copied.data());
    for (size_t i = 0; i < 4; ++i) assert(copied[i] == raw[i+4]);
    assert(weights.get("mtp.weight","F32",{2}).nbytes == 8);
    rejects([&]{ weights.bf16("mtp.weight", {2}); });
    rejects([&]{ weights.bf16("model.weight", {4}); });
    rejects([&]{ weights.copy_bf16("model.weight", {2,2}, 3, 2, copied.data()); });
    rejects([&]{ weights.copy_bf16("model.weight", {2,2}, 0, 1, nullptr); });
    rejects([&]{ weights.bf16("unknown", {1}); });
    f.write("model.safetensors.index.json", R"({"weight_map":{"missing":"a.safetensors"}})");
    rejects([&]{ NativeWeights bad(f.dir); });
    f.write("model.safetensors.index.json", R"({"weight_map":{"x":"../a.safetensors"}})");
    rejects([&]{ NativeWeights bad(f.dir); });
    fs::remove(f.dir / "model.safetensors.index.json");
    f.shard("model.safetensors", R"({"x":{"dtype":"BF16","shape":[3],"data_offsets":[0,8]}})", raw);
    NativeWeights malformed(f.dir);
    rejects([&]{ malformed.bf16("x",{3}); });
    f.write("config.json", R"({"model_type":"qwen4_moe","quantization_config":{"bits":4}})");
    rejects([&]{ NativeWeights quantized(f.dir); });
}
