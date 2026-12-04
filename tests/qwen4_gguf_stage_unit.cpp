#include "../src/qwen4/gguf_stage_weights.h"
#include <cassert>
#include <cstring>
#include <fstream>
#include <set>
#include <unistd.h>
using namespace qwen4;
template<class T>void put(std::ofstream& f,T x){f.write(reinterpret_cast<const char*>(&x),sizeof(x));}
void str(std::ofstream& f,const std::string& x){put<uint64_t>(f,x.size());f.write(x.data(),x.size());}
struct Mock:DeviceBackend{
    std::set<void*> live;int alloc=0,copies=0,fail=0;
    void* allocate(int,size_t n)override{++alloc;auto p=new unsigned char[n];live.insert(p);return p;}
    void upload(int,void* d,const void* s,size_t n)override{if(++copies==fail)throw std::runtime_error("copy");std::memcpy(d,s,n);}
    void release(int,void* p)noexcept override{assert(live.erase(p)==1);delete[] static_cast<unsigned char*>(p);}
};
template<class F>void rejects(F fn){bool bad=false;try{fn();}catch(const std::exception&){bad=true;}assert(bad);}
int main(){
    char pattern[]="/tmp/qwen4-gguf-stage-XXXXXX";auto p=mkdtemp(pattern);assert(p);
    const std::filesystem::path dir(p);
    {
        std::ofstream f(dir/"model.gguf",std::ios::binary);
        put<uint32_t>(f,0x46554747);put<uint32_t>(f,3);put<uint64_t>(f,2);put<uint64_t>(f,1);
        str(f,"general.architecture");put<uint32_t>(f,8);str(f,"qwen4exp");
        str(f,"blk.3.attn_q.weight");put<uint32_t>(f,2);put<uint64_t>(f,2);put<uint64_t>(f,4);
        put<uint32_t>(f,30);put<uint64_t>(f,0);
        str(f,"norm");put<uint32_t>(f,1);put<uint64_t>(f,2);put<uint32_t>(f,0);put<uint64_t>(f,32);
        while(static_cast<uint64_t>(f.tellp())%32)put<uint8_t>(f,0);
        for(uint16_t i=1;i<=8;++i)put<uint16_t>(f,i);
        for(int i=0;i<16;++i)put<uint8_t>(f,0);
        put<float>(f,1.0001f);put<float>(f,2.f);
    }
    {
        GgufWeights source(dir);Mock backend;
        GgufSpecs specs{{"blk.3.attn_q.weight",{"BF16",{4,2},3}},{"norm",{"F32",{2},3}}};
        const auto names=stage_tensor_names(specs,{0,4,false,24,0,0,0,0});
        rejects([&]{GgufStageWeights w(backend,0,23,source,specs,names,2,1);});
        assert(backend.alloc==0);
        {
            GgufStageWeights w(backend,0,24,source,specs,names,2,1);
            const uint16_t q[]={1,2,5,6},g[]={3,4,7,8};
            assert(w.used_bytes()==24&&backend.live.size()==2);
            assert(std::memcmp(w.bf16("blk.3.attn_q.weight.query",0,4),q,8)==0);
            assert(std::memcmp(w.bf16("blk.3.attn_q.weight.gate",0,4),g,8)==0);
            assert(w.f32("norm")[0]==1.0001f);
            rejects([&]{w.bf16("norm");});
            rejects([&]{w.bf16("blk.3.attn_q.weight.query",3,2);});
        }
        assert(backend.live.empty());backend.fail=backend.copies+2;
        rejects([&]{GgufStageWeights w(backend,0,24,source,specs,names,2,1);});
        assert(backend.live.empty());
    }
    std::filesystem::remove_all(dir);
}
