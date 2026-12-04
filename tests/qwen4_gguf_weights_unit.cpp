#include "../src/qwen4/gguf_weights.h"
#include <cassert>
#include <cstring>
#include <fstream>
#include <unistd.h>
using namespace qwen4;
template<class T>void put(std::ofstream& f,T x){f.write(reinterpret_cast<const char*>(&x),sizeof(x));}
void str(std::ofstream& f,const std::string& x){put<uint64_t>(f,x.size());f.write(x.data(),x.size());}
void fixture(const std::filesystem::path& path,uint32_t type=30,bool truncate=false,bool overlap=false){
    std::ofstream f(path,std::ios::binary);
    put<uint32_t>(f,0x46554747);put<uint32_t>(f,3);put<uint64_t>(f,overlap?2:1);put<uint64_t>(f,1);
    str(f,"general.architecture");put<uint32_t>(f,8);str(f,"qwen4exp");
    for(int i=0;i<(overlap?2:1);++i){
        str(f,i?"other":"weight");put<uint32_t>(f,2);put<uint64_t>(f,2);put<uint64_t>(f,3);
        put<uint32_t>(f,type);put<uint64_t>(f,0);
    }
    while(static_cast<uint64_t>(f.tellp())%32)put<uint8_t>(f,0);
    for(uint16_t i=0;i<(truncate?3:6);++i)put<uint16_t>(f,i+1);
}
template<class F>void rejects(F fn){bool bad=false;try{fn();}catch(const std::exception&){bad=true;}assert(bad);}
int main(){
    char pattern[]="/tmp/qwen4-gguf-XXXXXX";auto p=mkdtemp(pattern);assert(p);
    const std::filesystem::path dir(p),file=dir/"model.gguf";
    fixture(file);
    {
        GgufWeights w(dir);assert(w.payload_bytes()==12);
        const auto t=w.get("weight","BF16",{3,2});
        uint16_t raw[6];std::memcpy(raw,t.data,12);
        assert(raw[0]==1&&raw[5]==6);
        rejects([&]{w.get("weight","BF16",{2,3});});
        rejects([&]{w.get("weight","F32",{3,2});});
    }
    fixture(file,30,true);rejects([&]{GgufWeights w(dir);});
    fixture(file,30,false,true);rejects([&]{GgufWeights w(dir);});
    fixture(file,1);rejects([&]{GgufWeights w(dir);});
    std::filesystem::remove_all(dir);
}
