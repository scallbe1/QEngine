#include "../src/qwen4/kv_cache.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <set>

struct Mock: qwen4::DeviceBackend{
    std::set<void*> live;
    int allocs=0,copies=0,fail_alloc=0,fail_copy=0;
    void* allocate(int,size_t n) override{
        if(++allocs==fail_alloc)throw std::runtime_error("allocation injection");
        auto* p=std::malloc(n);if(!p)throw std::bad_alloc();
        live.insert(p);return p;
    }
    void upload(int,void* d,const void* s,size_t n) override{
        if(++copies==fail_copy)throw std::runtime_error("copy injection");
        std::memcpy(d,s,n);
    }
    void copy_device(int d,void* dst,const void* src,size_t n) override{upload(d,dst,src,n);}
    void release(int,void* p) noexcept override{assert(live.erase(p)==1);std::free(p);}
};
template<typename F>void reject(F f){bool bad=false;try{f();}catch(const std::exception&){bad=true;}assert(bad);}
int main(){
    using namespace qwen4;
    assert((KvCacheSpec{10,1048576,2,256,Kv16::fp16}.total_bytes()==20ULL*1024*1024*1024));
    Mock backend;
    const KvCacheSpec s{2,3,1,2,Kv16::bf16};
    assert(s.total_bytes()==48);
    reject([&]{KvCache c(backend,0,s,47);});assert(backend.allocs==0);
    backend.fail_alloc=3;
    reject([&]{KvCache c(backend,0,s,48);});assert(backend.live.empty());
    backend.fail_alloc=0;
    {
        KvCache c(backend,0,s,48);
        assert(c.allocated_bytes()==48&&c.view(0).committed_rows==0);
        const uint16_t k[]={0x3f80,0x8000},v[]={0x7fc1,0x0001};
        reject([&]{c.append_host(0,1,Kv16::bf16,k,v,2);});
        reject([&]{c.append_host(0,0,Kv16::fp16,k,v,2);});
        reject([&]{c.append_host(0,0,Kv16::bf16,k,v,1);});
        backend.fail_copy=backend.copies+2;
        reject([&]{c.append_host(0,0,Kv16::bf16,k,v,2);});
        assert(c.view(0).committed_rows==0);
        backend.fail_copy=0;
        c.append_device(0,0,Kv16::bf16,k,v,2);
        c.append_host(1,0,Kv16::bf16,k,v,2);
        assert(std::memcmp(c.view(0).keys,k,sizeof(k))==0);
        assert(std::memcmp(c.view(0).values,v,sizeof(v))==0);
        c.append_host(0,1,Kv16::bf16,k,v,2);
        reject([&]{c.truncate_all(2);});
        assert(c.view(0).committed_rows==2&&c.view(1).committed_rows==1);
        c.truncate_layer(0,1);
        assert(c.view(0).committed_rows==1&&c.view(1).committed_rows==1);
        c.truncate_all(1);
        c.append_host(0,1,Kv16::bf16,v,k,2);
        assert(std::memcmp(c.view(0).keys+2,v,sizeof(v))==0);
        c.append_host(0,2,Kv16::bf16,k,v,2);
        reject([&]{c.append_host(0,3,Kv16::bf16,k,v,2);});
        c.truncate_all(0);assert(c.view(0).committed_rows==0);
    }
    assert(backend.live.empty());
}
