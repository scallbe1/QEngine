#include "../src/qwen4/gguf_schema.h"
#include <iostream>
#include <iomanip>
int main(int argc,char** argv){
    if(argc!=2){std::cerr<<"usage: qwen4_gguf_inspect BF16-directory\n";return 2;}
    try{
        using namespace qwen4;
        GgufWeights w(argv[1]);validate_qwen4_gguf(w);
        const auto specs=qwen4_gguf_specs();
        constexpr size_t GiB=1ULL<<30;
        std::cout<<std::fixed<<std::setprecision(3)<<"Validated "<<specs.size()<<" tensor headers; "
                 <<w.payload_bytes()/double(GiB)<<" GiB payload\n";
        for(bool mtp:{false,true}){
            auto p=plan_qwen4_gguf(specs,{24*GiB,24*GiB,24*GiB,24*GiB},GiB,1048576,mtp);
            std::cout<<(mtp?"With embedded MTP":"Trunk only")<<" (1 GiB reserve per device)\n";
            for(size_t i=0;i<p.size();++i)std::cout<<"GPU "<<i<<" layers "<<p[i].first<<"-"<<p[i].last-1
              <<(p[i].mtp?" + MTP":"")<<" weights "<<p[i].weights/double(GiB)
              <<" GiB, estimated total "<<p[i].total()/double(GiB)<<" GiB"
              <<(p[i].total()>24*GiB?" OVER BUDGET":"")<<"\n";
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
