#pragma once
#include "device_weights.h"
#include "selected_attention_reference.h"
#include <vector>

namespace qwen4 {
struct KvCacheSpec {
    int layers, capacity, heads, dim;
    Kv16 format;
    size_t row_bytes() const;
    size_t layer_bytes() const; // K and V together
    size_t total_bytes() const;
};
struct KvLayerView {
    const uint16_t* keys;
    const uint16_t* values;
    int committed_rows;
    int capacity, heads, dim;
    Kv16 format;
};
// Single owner, one CUDA device, no implicit allocation growth or eviction.
// Backend must outlive cache. All transfers are synchronous. Before writing
// or truncating, caller must ensure previous asynchronous readers are done.
class KvCache {
public:
    KvCache(DeviceBackend& backend,int device,KvCacheSpec spec,size_t budget);
    ~KvCache();
    KvCache(const KvCache&)=delete;
    KvCache& operator=(const KvCache&)=delete;
    size_t allocated_bytes() const {return spec_.total_bytes();}
    int device() const {return device_;}
    KvLayerView view(int layer) const;
    void truncate_layer(int layer,int length);
    void append_host(int layer,int position,Kv16 format,const uint16_t* k,const uint16_t* v,
                     size_t elements);
    void append_device(int layer,int position,Kv16 format,const uint16_t* k,const uint16_t* v,
                       size_t elements);
    // Logical KV-only rollback. Does not erase bytes or restore DeltaNet,
    // Engram or indexer state. Validates every layer before changing metadata.
    void truncate_all(int length);
private:
    struct Layer {void* k=nullptr;void* v=nullptr;int length=0;};
    DeviceBackend& backend_;
    int device_;
    KvCacheSpec spec_;
    std::vector<Layer> layers_;
    void release() noexcept;
    void append(bool device_source,int layer,int position,Kv16 format,
                const uint16_t* k,const uint16_t* v,size_t elements);
};
} // namespace qwen4
