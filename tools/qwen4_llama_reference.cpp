// Build against the user's installed llama.cpp C API; deliberately independent
// of QEngine. CPU default avoids needing another simultaneous GPU allocation.
#include "llama.h"
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int integer(const std::string& s,int lo,int hi){
    size_t n=0;const long long v=std::stoll(s,&n);
    if(n!=s.size()||v<lo||v>hi)throw std::invalid_argument("invalid integer: "+s);
    return static_cast<int>(v);
}
struct Backend {
    Backend(){llama_backend_init();}
    ~Backend(){llama_backend_free();}
};
}
int main(int argc,char** argv){
    if(argc<4||argc>7){
        std::cerr<<"usage: qwen4_llama_reference FIRST-GGUF TOKEN,ID,... OUTPUT.bin [context=4096] [threads=24] [gpu_layers=0]\n";
        return 2;
    }
    try{
        std::vector<llama_token> tokens;
        std::istringstream in(argv[2]);std::string s;
        while(std::getline(in,s,','))tokens.push_back(integer(s,0,248319));
        const int context=argc>4?integer(argv[4],1,1048576):4096;
        const int threads=argc>5?integer(argv[5],1,256):24;
        const int gpu_layers=argc>6?integer(argv[6],0,1000):0;
        if(tokens.empty()||tokens.size()>static_cast<size_t>(context))
            throw std::invalid_argument("invalid prompt length");
        std::unique_ptr<FILE,decltype(&std::fclose)> output(std::fopen(argv[3],"wbx"),&std::fclose);
        if(!output)throw std::runtime_error("cannot exclusively create reference output");
        Backend backend;
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=gpu_layers;
        mp.use_mmap=true;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),&llama_model_free);
        if(!model)throw std::runtime_error("reference model load failed");
        const auto* vocab=llama_model_get_vocab(model.get());
        const int count=llama_vocab_n_tokens(vocab);
        if(count!=248320)throw std::runtime_error("reference vocabulary mismatch");
        auto cp=llama_context_default_params();
        cp.n_ctx=context;cp.n_batch=1;cp.n_ubatch=1;cp.n_seq_max=1;
        cp.n_threads=threads;cp.n_threads_batch=threads;
        cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),&llama_free);
        if(!ctx)throw std::runtime_error("reference context initialization failed");
        for(size_t i=0;i<tokens.size();++i){
            auto batch=llama_batch_get_one(&tokens[i],1);
            if(llama_decode(ctx.get(),batch)!=0)throw std::runtime_error("reference decode failed");
            const float* logits=llama_get_logits_ith(ctx.get(),-1);
            if(!logits||std::fwrite(logits,sizeof(float),count,output.get())!=static_cast<size_t>(count))
                throw std::runtime_error("reference logits unavailable or write failed");
            std::cout<<"reference position "<<i<<" token "<<tokens[i]<<std::endl;
        }
        if(std::fflush(output.get())!=0)throw std::runtime_error("reference flush failed");
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
