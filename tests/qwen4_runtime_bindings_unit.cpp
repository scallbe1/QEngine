#include "../src/qwen4/runtime_bindings.h"
#include <cassert>
#include <cstring>
#include <fstream>
#include <set>
#include <unistd.h>
using namespace qwen4;
struct Mock:DeviceBackend{
    std::set<void*> live;int allocations=0,copies=0,fail=0;
    void* allocate(int,size_t n)override{++allocations;auto p=new unsigned char[n];live.insert(p);return p;}
    void upload(int,void* d,const void* s,size_t n)override{
        if(++copies==fail)throw std::runtime_error("copy failure");
        std::memcpy(d,s,n);
    }
    void release(int,void* p)noexcept override{assert(live.erase(p)==1);delete[] static_cast<unsigned char*>(p);}
};
template<typename F>void rejects(F f){bool bad=false;try{f();}catch(const std::exception&){bad=true;}assert(bad);}
int main(){
    char pattern[]="/tmp/qwen4-binding-XXXXXX";
    const auto p=mkdtemp(pattern);assert(p);
    const auto path=std::filesystem::path(p);
    std::ofstream(path/"config.json")<<R"({"model_type":"qwen4_moe"})";
    const uint16_t payload[]={1,2,3,4,5,6,7,8,0,0x3f80};
    const std::string header=R"({"q":{"dtype":"BF16","shape":[4,2],"data_offsets":[0,16]},"a":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]}})";
    {
        std::ofstream file(path/"model.safetensors",std::ios::binary);
        const uint64_t n=header.size();
        file.write(reinterpret_cast<const char*>(&n),8);
        file.write(header.data(),header.size());
        file.write(reinterpret_cast<const char*>(payload),sizeof(payload));
    }
    std::ofstream(path/"manifest.json")<<R"({"schema_version":1,"candidate_layout":"upstream-flash-next","validated_trunk_headers":true,"errors":[],"required_roles":2,"bound_source_bytes":20,"bindings":{"layers.3.q_gate":{"tensor":"q","shape":[4,2],"dtype":"BF16","layout":"split_per_head_q_then_gate","bytes":16},"layers.0.A_log":{"tensor":"a","shape":[2],"dtype":"BF16","layout":"widen_then_negative_exp","bytes":4}}})";
    {
        NativeWeights source(path);
        RuntimeBindings b(source,path/"manifest.json");
        auto requests=stage_requests(b,{"layers.3.q_gate","layers.0.A_log"},2,1,1,1);
        Mock backend;
        rejects([&]{StagedBindings s(backend,0,23,b,requests);});
        assert(backend.allocations==0);
        {
            StagedBindings s(backend,0,24,b,requests);
            const uint16_t q[]={1,2,5,6},g[]={3,4,7,8};
            assert(s.used_bytes()==24);
            assert(std::memcmp(s.view("layers.3.q").data,q,sizeof(q))==0);
            assert(std::memcmp(s.view("layers.3.gate").data,g,sizeof(g))==0);
            float a[2];std::memcpy(a,s.view("layers.0.A_log").data,sizeof(a));
            assert(a[0]==-1.f&&a[1]<-2.71f&&a[1]>-2.72f);
        }
        assert(backend.live.empty());
        backend.fail=backend.copies+2;
        rejects([&]{StagedBindings s(backend,0,24,b,requests);});
        assert(backend.live.empty());
        auto invalid=requests;invalid[0].spans[0].count=100;
        const int before=backend.allocations;
        rejects([&]{StagedBindings s(backend,0,24,b,invalid);});
        assert(backend.allocations==before);
    }
    std::filesystem::remove_all(path);
}
