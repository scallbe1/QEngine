#pragma once
#include "native_weights.h"
#include <cstdint>
#include <vector>

namespace qwen4 {
struct EngramShard {
    std::string tensor;
    size_t rows;
};

// Immutable, read-only view of row-major BF16 table shards, concatenated
// in explicitly supplied logical order. NativeWeights must outlive this view.
// This does not determine Qwen4's hash function or physical shard ordering.
class EngramTable {
public:
    EngramTable(const NativeWeights& weights, size_t width,
                const std::vector<EngramShard>& shards);
    // Contiguous mapped BF16 table, source mapping must outlive this view.
    explicit EngramTable(const TensorInfo& tensor);
    size_t rows() const { return ends_.back(); }
    size_t width() const { return width_; }
    size_t payload_bytes() const { return payload_bytes_; }

    // Copies exact original BF16 bits; destination capacity is in elements.
    // Duplicate indices are allowed; invalid indices reject before any copy.
    void gather(const std::vector<uint64_t>& row_ids, uint16_t* destination,
                size_t capacity_elements) const;
private:
    size_t width_, payload_bytes_ = 0;
    std::vector<size_t> ends_;
    std::vector<const char*> data_;
};
} // namespace qwen4
