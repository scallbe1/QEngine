#include "engram_table.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace qwen4 {
EngramTable::EngramTable(const NativeWeights& weights, size_t width,
                         const std::vector<EngramShard>& shards)
    : width_(width) {
    if (!width || width > static_cast<size_t>(std::numeric_limits<long long>::max())
        || shards.empty())
        throw std::invalid_argument("invalid Engram table dimensions");
    std::set<std::string> names;
    size_t total_rows = 0;
    for (const auto& shard : shards) {
        if (shard.tensor.empty() || !names.insert(shard.tensor).second || !shard.rows ||
            shard.rows > static_cast<size_t>(std::numeric_limits<long long>::max()))
            throw std::invalid_argument("invalid or duplicate Engram shard");
        const auto& t = weights.bf16(shard.tensor,
            {static_cast<long long>(shard.rows), static_cast<long long>(width)});
        if (shard.rows > std::numeric_limits<size_t>::max() - total_rows ||
            t.nbytes > std::numeric_limits<size_t>::max() - payload_bytes_)
            throw std::overflow_error("Engram table size overflow");
        total_rows += shard.rows;
        payload_bytes_ += t.nbytes;
        ends_.push_back(total_rows);
        data_.push_back(t.data);
    }
}

EngramTable::EngramTable(const TensorInfo& t):width_(0){
    if(t.dtype!="BF16"||t.shape.size()!=2||t.shape[0]<=0||t.shape[1]<=0||!t.data||
       static_cast<uint64_t>(t.shape[1])>std::numeric_limits<size_t>::max()/2||
       static_cast<uint64_t>(t.shape[0])>std::numeric_limits<size_t>::max()/2/static_cast<size_t>(t.shape[1]))
        throw std::invalid_argument("invalid contiguous Engram tensor");
    width_=static_cast<size_t>(t.shape[1]);
    const size_t rows=static_cast<size_t>(t.shape[0]);
    payload_bytes_=rows*width_*2;
    if(t.nbytes!=payload_bytes_)throw std::invalid_argument("Engram tensor byte mismatch");
    ends_.push_back(rows);data_.push_back(t.data);
}
void EngramTable::gather(const std::vector<uint64_t>& row_ids, uint16_t* destination,
                         size_t capacity_elements) const {
    if (row_ids.size() > capacity_elements / width_ ||
        row_ids.size() > std::numeric_limits<size_t>::max() / sizeof(uint16_t) / width_ ||
        (!row_ids.empty() && !destination))
        throw std::invalid_argument("Engram destination too small or null");
    for (uint64_t id : row_ids)
        if (id >= rows()) throw std::out_of_range("Engram row outside table");

    for (size_t i = 0; i < row_ids.size(); ++i) {
        const size_t id = static_cast<size_t>(row_ids[i]);
        const size_t shard = std::upper_bound(ends_.begin(), ends_.end(), id) - ends_.begin();
        const size_t local = id - (shard ? ends_[shard - 1] : 0);
        const size_t row_bytes = width_ * sizeof(uint16_t);
        std::memcpy(destination + i * width_, data_[shard] + local * row_bytes, row_bytes);
    }
}
} // namespace qwen4
