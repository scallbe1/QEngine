#include "../src/qwen4/gguf_model_executor.h"
#include "../src/qwen4/token_io_reference.h"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <set>
#include <limits>
namespace {
int integer(const std::string& s,int lo,int hi){
    size_t n=0;const long long v=std::stoll(s,&n);
    if(n!=s.size()||v<lo||v>hi)throw std::invalid_argument("invalid integer: "+s);
    return static_cast<int>(v);
}
std::vector<int> list(const std::string& s,int max){
    std::vector<int> v;
    std::istringstream in(s);std::string item;
    if(s.empty()||s.back()==',')throw std::invalid_argument("invalid integer list");
    while(std::getline(in,item,','))v.push_back(integer(item,0,max));
    return v;
}
void usage(){
    std::cerr<<"usage: qwen4_gguf_decode BF16-directory --tokens ID,ID,... [--devices 0,1,2,3]"
             <<" [--context 4096] [--generate 0] [--reserve-mib 1024] [--logits-out FILE]\n";
}
}
int main(int argc,char** argv){
    if(argc<2){usage();return 2;}
    try{
        std::vector<int> devices{0,1,2,3},tokens;
        int context=4096,generate=0,reserve=1024;
        std::string dump;
        std::set<std::string> seen;
        for(int i=2;i<argc;i+=2){
            if(i+1==argc)throw std::invalid_argument("missing option value");
            const std::string k=argv[i],v=argv[i+1];
            if(!seen.insert(k).second)throw std::invalid_argument("duplicate option: "+k);
            if(k=="--tokens")tokens=list(v,248319);
            else if(k=="--devices")devices=list(v,255);
            else if(k=="--context")context=integer(v,1,1048576);
            else if(k=="--generate")generate=integer(v,0,1048576);
            else if(k=="--reserve-mib")reserve=integer(v,64,24576);
            else if(k=="--logits-out")dump=v;
            else throw std::invalid_argument("unknown option: "+k);
        }
        if(tokens.empty()||tokens.size()+static_cast<size_t>(std::max(0,generate-1))>static_cast<size_t>(context))
            throw std::invalid_argument("prompt and generation exceed context or prompt is empty");
        std::unique_ptr<FILE,decltype(&std::fclose)> file(nullptr,&std::fclose);
        if(!dump.empty()){
            file.reset(std::fopen(dump.c_str(),"wbx"));
            if(!file)throw std::runtime_error("cannot exclusively create logits output");
        }
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        qwen4::GgufModelExecutor model(argv[1],devices,context,size_t(reserve)*1024*1024);
        std::cout<<"load_seconds "<<std::chrono::duration<double>(Clock::now()-start).count()<<"\n";
        for(const auto& r:model.reports())
            std::cout<<"gpu "<<r.device<<" allocated_bytes "<<r.allocated<<" free_before "<<r.free_before<<"\n";
        std::vector<float> logits;
        start=Clock::now();
        for(int tok:tokens){
            logits=model.forward(tok);
            if(file&&std::fwrite(logits.data(),sizeof(float),logits.size(),file.get())!=logits.size())
                throw std::runtime_error("failed writing logits trace");
            std::cout<<"position "<<model.position()-1<<" input "<<tok
                     <<" next "<<qwen4::greedy_token(logits.data(),static_cast<int>(logits.size()))<<std::endl;
        }
        if(file&&std::fflush(file.get())!=0)throw std::runtime_error("failed flushing logits trace");
        std::cout<<"prompt_tokens "<<tokens.size()<<" seconds "<<std::chrono::duration<double>(Clock::now()-start).count()<<"\n";
        start=Clock::now();
        int emitted=0;
        for(int i=0;i<generate;++i){
            const int next=qwen4::greedy_token(logits.data(),static_cast<int>(logits.size()));
            std::cout<<"generated "<<next<<std::endl;++emitted;
            if(next==248046||i+1==generate)break;
            logits=model.forward(next);
        }
        std::cout<<"generated_tokens "<<emitted<<" seconds "<<std::chrono::duration<double>(Clock::now()-start).count()<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"qwen4: "<<e.what()<<"\n";usage();return 1;}
}
