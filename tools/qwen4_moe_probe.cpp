// Independent CPU diagnostic from saved HC/MoE activations and native GGUF.
// Does not initialize CUDA, load all experts into RAM or run the trunk.
#include "../src/qwen4/gguf_weights.h"
#include "../src/qwen4/gguf_schema.h"
#include "../src/qwen4/moe_parity_probe.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace {
constexpr int hidden=2048,intermediate=512,experts=256,topk=8;
constexpr size_t expert_elements=static_cast<size_t>(hidden)*intermediate;
using qwen4::RoutedExpert;
struct Weights {
    const float *router,*shared_gate;
    const uint16_t *gate,*up,*down,*sg,*su,*sd;
};
std::vector<float> read_row(const std::filesystem::path& path){
    std::ifstream stream(path,std::ios::binary|std::ios::ate);
    if(!stream||stream.tellg()!=std::streamoff(hidden*sizeof(float)))
        throw std::runtime_error("invalid activation file: "+path.string());
    std::vector<float> row(hidden);
    stream.seekg(0);
    if(!stream.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(float)))
        throw std::runtime_error("cannot read activation: "+path.string());
    for(float x:row)if(!std::isfinite(x))throw std::runtime_error("nonfinite activation: "+path.string());
    return row;
}
Weights bind(const qwen4::GgufWeights& source,int layer){
    const std::string p="blk."+std::to_string(layer)+".";
    auto f=[&](const char* name,const std::vector<long long>& shape){
        return reinterpret_cast<const float*>(source.get(p+name,"F32",shape).data);
    };
    auto b=[&](const char* name,const std::vector<long long>& shape){
        return reinterpret_cast<const uint16_t*>(source.get(p+name,"BF16",shape).data);
    };
    return {f("ffn_gate_inp.weight",{experts,hidden}),f("ffn_gate_inp_shexp.weight",{1,hidden}),
            b("ffn_gate_exps.weight",{experts,intermediate,hidden}),
            b("ffn_up_exps.weight",{experts,intermediate,hidden}),
            b("ffn_down_exps.weight",{experts,hidden,intermediate}),
            b("ffn_gate_shexp.weight",{intermediate,hidden}),
            b("ffn_up_shexp.weight",{intermediate,hidden}),
            b("ffn_down_shexp.weight",{hidden,intermediate})};
}
float dot(const float* w,const std::vector<float>& x){
    double sum=0;
    for(size_t i=0;i<x.size();++i)sum+=static_cast<double>(w[i])*x[i];
    return static_cast<float>(sum);
}
struct Route {
    std::vector<RoutedExpert> selected;
    std::vector<float> logits;
    float shared,margin;
    int ninth;
};
Route route(const Weights& w,const std::vector<float>& input){
    Route r{};
    for(int i=0;i<experts;++i)r.logits.push_back(dot(w.router+static_cast<size_t>(i)*hidden,input));
    r.selected=qwen4::route_logits(r.logits,topk,qwen4::RoutingPolicy::normalized_topk);
    auto nine=qwen4::route_logits(r.logits,topk+1,qwen4::RoutingPolicy::normalized_topk);
    r.ninth=nine.back().id;
    r.margin=r.logits[r.selected.back().id]-r.logits[r.ninth];
    r.shared=qwen4::shared_gate_sigmoid(dot(w.shared_gate,input));
    return r;
}
void report(const char* label,const Route& r){
    std::cout<<label<<" top8:";
    for(auto e:r.selected)std::cout<<" "<<e.id<<":"<<e.weight;
    std::cout<<" ninth="<<r.ninth<<" margin="<<r.margin<<" shared_gate="<<r.shared<<"\n";
}
std::vector<float> compute(const Weights& w,const std::vector<float>& input,const Route& r,bool round){
    std::vector<float> out(hidden,0.f);
    auto add=[&](const uint16_t* g,const uint16_t* u,const uint16_t* d,float coeff){
        auto y=qwen4::probe_expert(g,u,d,input,intermediate,round);
        for(int i=0;i<hidden;++i)out[i]=std::fma(coeff,y[i],out[i]);
    };
    for(auto e:r.selected){
        const size_t off=static_cast<size_t>(e.id)*expert_elements;
        add(w.gate+off,w.up+off,w.down+off,e.weight);
    }
    add(w.sg,w.su,w.sd,r.shared);
    return out;
}
}
int main(int argc,char** argv){
    try{
        if(argc!=5)throw std::invalid_argument("usage: qwen4_moe_probe GGUF-DIR REF-TRACE QE-TRACE LAYER");
        size_t used=0;
        const int layer=std::stoi(argv[4],&used);
        if(used!=std::string(argv[4]).size()||layer<0||layer>=40)
            throw std::invalid_argument("invalid trunk layer");
        const auto suffix=std::to_string(layer);
        const auto ref=std::filesystem::path(argv[2]),qe=std::filesystem::path(argv[3]);
        const auto rx=read_row(ref/("hc_mixed-"+suffix+".1.f32"));
        const auto qx=read_row(qe/("hc_mixed-"+suffix+".1.f32"));
        const auto ry=read_row(ref/("ffn_out-"+suffix+".0.f32"));
        const auto qy=read_row(qe/("ffn_out-"+suffix+".0.f32"));
        const qwen4::GgufWeights source(argv[1]);
        const auto w=bind(source,layer);
        const auto rr=route(w,rx),qr=route(w,qx);
        std::cout<<std::setprecision(9)<<"layer "<<layer<<"\n";
        report("reference-input reconstructed",rr);report("QEngine-input reconstructed",qr);
        int overlap=0;
        for(auto a:rr.selected)for(auto b:qr.selected)if(a.id==b.id)++overlap;
        std::cout<<"top8 overlap "<<overlap<<"/8\n";
        const auto q32=compute(w,qx,qr,false),r32=compute(w,rx,rr,false);
        const auto r16=compute(w,rx,rr,true);
        const auto cross=compute(w,qx,rr,false);
        using qwen4::probe_relative_l2;
        std::cout<<"observed input relative L2 "<<probe_relative_l2(rx,qx)<<"\n"
                 <<"observed output relative L2 "<<probe_relative_l2(ry,qy)<<"\n"
                 <<"FP32 reconstruction vs QEngine output "<<probe_relative_l2(qy,q32)<<"\n"
                 <<"FP32 reconstruction vs reference output "<<probe_relative_l2(ry,r32)<<"\n"
                 <<"BF16 activation reconstruction vs reference output "<<probe_relative_l2(ry,r16)<<"\n"
                 <<"same reference route with QEngine input vs reference-input reconstruction "<<probe_relative_l2(r32,cross)<<"\n"
                 <<"changed route vs same reference route (QEngine input) "<<probe_relative_l2(cross,q32)<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
