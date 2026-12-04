#include "kv_cache.h"
#include <limits>
#include <stdexcept>

namespace qwen4 {
namespace {
size_t multiply(size_t a,size_t b){
    if(b&&a>std::numeric_limits<size_t>::max()/b)
        throw std::overflow_error("KV cache byte count overflow");
    return a*b;
}
}
size_t KvCacheSpec::row_bytes() const{
    validate_format(format);
    if(layers<=0||layers>40||capacity<=0||capacity>1048576||
       heads<=0||heads>256||dim<=0||dim>4096)
        throw std::invalid_argument("invalid KV cache specification");
    return multiply(multiply(heads,dim),sizeof(uint16_t));
}
size_t KvCacheSpec::layer_bytes() const{return multiply(multiply(row_bytes(),capacity),2);}
size_t KvCacheSpec::total_bytes() const{return multiply(layer_bytes(),layers);}
KvCache::KvCache(DeviceBackend& backend,int device,KvCacheSpec spec,size_t budget)
    :backend_(backend),device_(device),spec_(spec){
    if(device<0||spec.total_bytes()>budget)throw std::invalid_argument("KV cache budget exceeded or invalid device");
    layers_.resize(spec.layers);
    const size_t bytes=spec.layer_bytes()/2;
    try{
        for(auto& l:layers_){
            l.k=backend_.allocate(device_,bytes);
            if(!l.k)throw std::runtime_error("KV key allocation returned null");
            l.v=backend_.allocate(device_,bytes);
            if(!l.v)throw std::runtime_error("KV value allocation returned null");
        }
    }catch(...){release();throw;}
}
KvCache::~KvCache(){release();}
void KvCache::release() noexcept{
    for(auto& l:layers_){
        if(l.v)backend_.release(device_,l.v);
        if(l.k)backend_.release(device_,l.k);
        l.v=l.k=nullptr;
    }
}
KvLayerView KvCache::view(int layer) const{
    if(layer<0||layer>=spec_.layers)throw std::out_of_range("invalid KV layer");
    const auto& l=layers_[layer];
    return {static_cast<const uint16_t*>(l.k),static_cast<const uint16_t*>(l.v),
            l.length,spec_.capacity,spec_.heads,spec_.dim,spec_.format};
}
void KvCache::append_host(int l,int p,Kv16 f,const uint16_t* k,const uint16_t* v,size_t n){
    append(false,l,p,f,k,v,n);
}
void KvCache::append_device(int l,int p,Kv16 f,const uint16_t* k,const uint16_t* v,size_t n){
    append(true,l,p,f,k,v,n);
}
void KvCache::append(bool device_source,int layer,int position,Kv16 format,
                     const uint16_t* k,const uint16_t* v,size_t elements){
    if(layer<0||layer>=spec_.layers)throw std::out_of_range("invalid KV layer");
    auto& l=layers_[layer];
    const size_t bytes=spec_.row_bytes();
    if(position!=l.length||position>=spec_.capacity||format!=spec_.format||
       !k||!v||elements!=bytes/sizeof(uint16_t))
        throw std::invalid_argument("invalid KV append position, format or row");
    auto* kd=static_cast<unsigned char*>(l.k)+static_cast<size_t>(position)*bytes;
    auto* vd=static_cast<unsigned char*>(l.v)+static_cast<size_t>(position)*bytes;
    if(device_source){
        backend_.copy_device(device_,kd,k,bytes);
        backend_.copy_device(device_,vd,v,bytes);
    }else{
        backend_.upload(device_,kd,k,bytes);
        backend_.upload(device_,vd,v,bytes);
    }
    // Failed second transfer never exposes a partially written row.
    ++l.length;
}
void KvCache::truncate_layer(int layer,int length){
    if(layer<0||layer>=spec_.layers)throw std::out_of_range("invalid KV layer");
    if(length<0||length>layers_[layer].length)throw std::invalid_argument("invalid KV length");
    layers_[layer].length=length;
}
void KvCache::truncate_all(int length){
    if(length<0)throw std::invalid_argument("negative KV length");
    for(const auto& l:layers_)if(length>l.length)
        throw std::invalid_argument("cannot grow cache by truncation");
    for(auto& l:layers_)l.length=length;
}
} // namespace qwen4
