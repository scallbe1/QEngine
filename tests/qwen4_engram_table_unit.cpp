#include "../src/qwen4/engram_table.h"
#include <array>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;
struct Fixture {
    fs::path dir;
    Fixture() {
        char pattern[] = "/tmp/qwen4-engram-XXXXXX";
        const char* path = mkdtemp(pattern);
        if (!path) throw std::runtime_error("mkdtemp failed");
        dir = path;
        std::ofstream(dir / "config.json") << R"({"model_type":"qwen4_moe"})";
        std::ofstream(dir / "model.safetensors.index.json") <<
            R"({"weight_map":{"table.0":"a.safetensors","table.1":"b.safetensors"}})";
        shard("a.safetensors", R"({"table.0":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})",
              {0x0000,0x8000,0x3f80,0x7fc1});
        shard("b.safetensors", R"({"table.1":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}})",
              {0xff80,0x0001});
    }
    ~Fixture() { fs::remove_all(dir); }
    void shard(const std::string& name, const std::string& header,
               const std::vector<uint16_t>& data) {
        std::ofstream f(dir / name, std::ios::binary);
        const uint64_t n = header.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(header.data(), header.size());
        f.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(uint16_t));
    }
};
template <typename Fn> void rejects(Fn fn) {
    bool failed = false;
    try { fn(); } catch (const std::exception&) { failed = true; }
    assert(failed);
}
int main() {
    Fixture f;
    qwen4::NativeWeights weights(f.dir);
    qwen4::EngramTable table(weights, 2, {{"table.0",2},{"table.1",1}});
    assert(table.rows()==3 && table.width()==2 && table.payload_bytes()==12);
    std::array<uint16_t,8> out{};
    table.gather({2,0,1,2},out.data(),out.size());
    const std::array<uint16_t,8> expected{0xff80,0x0001,0x0000,0x8000,
                                           0x3f80,0x7fc1,0xff80,0x0001};
    assert(out==expected);
    rejects([&]{ table.gather({0,3},out.data(),out.size()); });
    assert(out==expected);
    rejects([&]{ table.gather({std::numeric_limits<uint64_t>::max()},out.data(),out.size()); });
    rejects([&]{ table.gather({0,1},out.data(),3); });
    rejects([&]{ table.gather({0},nullptr,2); });
    table.gather({},nullptr,0);
    rejects([&]{ qwen4::EngramTable bad(weights,0,{{"table.0",2}}); });
    rejects([&]{ qwen4::EngramTable bad(weights,2,{}); });
    rejects([&]{ qwen4::EngramTable bad(weights,2,{{"table.0",2},{"table.0",2}}); });
    rejects([&]{ qwen4::EngramTable bad(weights,2,{{"table.0",1}}); });
    rejects([&]{ qwen4::EngramTable bad(weights,2,{{"missing",1}}); });
    qwen4::EngramTable reverse(weights,2,{{"table.1",1},{"table.0",2}});
    reverse.gather({0},out.data(),out.size());
    assert(out[0]==0xff80 && out[1]==0x0001);
}
