#include "native_weights.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace qwen4 {
namespace {
Json read_json(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::string content((std::istreambuf_iterator<char>(in)), {});
    Json value = Json::parse(content);
    if (value.type != Json::Obj)
        throw std::runtime_error("expected JSON object: " + path.string());
    return value;
}

size_t width(const std::string& dtype) {
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F32" || dtype == "I32") return 4;
    if (dtype == "F64" || dtype == "I64") return 8;
    throw std::runtime_error("unsupported native tensor dtype: " + dtype);
}

size_t bytes_for(const std::vector<long long>& shape, size_t item) {
    size_t count = 1;
    for (auto dim : shape) {
        if (dim < 0 || (dim && count > std::numeric_limits<size_t>::max() /
                                        static_cast<size_t>(dim)))
            throw std::runtime_error("invalid or overflowing tensor shape");
        count *= static_cast<size_t>(dim);
    }
    if (count > std::numeric_limits<size_t>::max() / item)
        throw std::runtime_error("tensor byte count overflow");
    return count * item;
}

void validate_config(const Json& config) {
    const auto& text = config.has("text_config") ? config["text_config"] : config;
    auto qwen = [](const Json& j) {
        return j.has("model_type") && j["model_type"].str == "qwen4_moe";
    };
    if (!qwen(config) && !qwen(text))
        throw std::runtime_error("expected native qwen4_moe config");
    for (auto j : {&config, &text}) {
        if (j->has("quantization_config") &&
            (*j)["quantization_config"].type != Json::Null)
            throw std::runtime_error("quantized checkpoint not allowed in native loader");
    }
}

bool shard_name(const std::string& value) {
    const std::string suffix = ".safetensors";
    return value.size() > suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0 &&
           value.find('/') == std::string::npos && value.find('\\') == std::string::npos &&
           value.find('\0') == std::string::npos;
}
} // namespace

NativeWeights::NativeWeights(const std::filesystem::path& directory) {
    validate_config(read_json(directory / "config.json"));
    const auto index = directory / "model.safetensors.index.json";
    if (!std::filesystem::exists(index)) {
        weights_.open((directory / "model.safetensors").string());
        return;
    }
    const auto root = read_json(index);
    const auto& map = root["weight_map"];
    if (map.type != Json::Obj || map.obj.empty())
        throw std::runtime_error("empty or invalid checkpoint weight_map");
    std::map<std::string, std::set<std::string>> shards;
    for (const auto& [name, value] : map.obj) {
        if (name.empty() || value.type != Json::Str || !shard_name(value.str))
            throw std::runtime_error("invalid checkpoint shard entry: " + name);
        shards[value.str].insert(name);
    }
    // Only indexed names are exposed: no shadowing from unrelated files.
    for (const auto& [file, names] : shards) {
        weights_.open((directory / file).string(), &names);
        for (const auto& name : names) {
            if (!weights_.has(name))
                throw std::runtime_error("indexed tensor missing: " + name);
        }
    }
}

const TensorInfo& NativeWeights::get(const std::string& name, const std::string& dtype,
                                    const std::vector<long long>& shape) const {
    const auto& t = weights_.get(name);
    if (t.dtype != dtype || t.shape != shape)
        throw std::runtime_error("native tensor dtype or shape mismatch: " + name);
    if (t.nbytes != bytes_for(shape, width(dtype)))
        throw std::runtime_error("native tensor byte count mismatch: " + name);
    return t;
}

void NativeWeights::copy_bf16(const std::string& name, const std::vector<long long>& shape,
                              size_t offset, size_t count, void* destination) const {
    const auto& t = bf16(name, shape);
    const size_t elements = t.nbytes / 2;
    if (offset > elements || count > elements - offset || (count && !destination))
        throw std::runtime_error("native tensor copy outside bounds: " + name);
    if (count) std::memcpy(destination, t.data + 2 * offset, 2 * count);
}
} // namespace qwen4
