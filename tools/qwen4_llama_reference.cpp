// Build against the user's installed llama.cpp C API; deliberately independent
// of QEngine. CPU default avoids needing another simultaneous GPU allocation.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../src/qwen4/activation_trace.h"
#include <map>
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
struct Trace {
    const char* directory=nullptr;
    bool active=false;
    std::map<std::string,int> occurrences;
    std::string error;
};
bool trace_eval(ggml_tensor* tensor,bool ask,void* opaque){
    auto& t=*static_cast<Trace*>(opaque);
    if(!t.directory)return !ask;
    const std::string name=tensor->name;
    const bool selected=qwen4::reference_trace_name(name);
    if(!selected||tensor->type!=GGML_TYPE_F32||!ggml_is_contiguous(tensor))return ask?false:true;
    if(ask)return true;
    if(!t.active)return true;
    try{
        std::vector<float> host(static_cast<size_t>(ggml_nelements(tensor)));
        ggml_backend_tensor_get(tensor,host.data(),0,host.size()*sizeof(float));
        qwen4::write_activation(t.directory,name,t.occurrences[name]++,host.data(),host.size());
        return true;
    }catch(const std::exception& e){t.error=e.what();return false;}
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
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),&llama_model_free);
        if(!model)throw std::runtime_error("reference model load failed");
        const auto* vocab=llama_model_get_vocab(model.get());
        const int count=llama_vocab_n_tokens(vocab);
        if(count!=248320)throw std::runtime_error("reference vocabulary mismatch");
        Trace trace;
        trace.directory=qwen4::trace_directory();
        const int trace_position=trace.directory?qwen4::parse_trace_position(std::getenv("QWEN4_TRACE_POSITION")):0;
        if(trace.directory&&static_cast<size_t>(trace_position)>=tokens.size())
            throw std::invalid_argument("trace position outside supplied tokens");
        auto cp=llama_context_default_params();
        if(trace.directory){cp.cb_eval=trace_eval;cp.cb_eval_user_data=&trace;}
        cp.n_ctx=context;cp.n_batch=1;cp.n_ubatch=1;cp.n_seq_max=1;
        cp.n_threads=threads;cp.n_threads_batch=threads;
        cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),&llama_free);
        if(!ctx)throw std::runtime_error("reference context initialization failed");
        for(size_t i=0;i<tokens.size();++i){
            trace.active=i==static_cast<size_t>(trace_position);
            auto batch=llama_batch_get_one(&tokens[i],1);
            const auto status=llama_decode(ctx.get(),batch);
            if(!trace.error.empty())throw std::runtime_error(trace.error);
            if(status!=0)throw std::runtime_error("reference decode failed");
            trace.active=false;
            const float* logits=llama_get_logits_ith(ctx.get(),-1);
            if(!logits||std::fwrite(logits,sizeof(float),count,output.get())!=static_cast<size_t>(count))
                throw std::runtime_error("reference logits unavailable or write failed");
            std::cout<<"reference position "<<i<<" token "<<tokens[i]<<std::endl;
        }
        if(std::fflush(output.get())!=0)throw std::runtime_error("reference flush failed");
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
