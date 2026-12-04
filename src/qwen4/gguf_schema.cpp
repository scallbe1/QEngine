#include "gguf_schema.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
namespace qwen4 {
size_t GgufSpec::bytes()const{
    if(dtype!="BF16"&&dtype!="F32")throw std::runtime_error("unsupported GGUF dtype");
    size_t n=dtype=="BF16"?2:4;
    for(auto d:shape){
        if(d<=0||static_cast<uint64_t>(d)>std::numeric_limits<size_t>::max()/n)
            throw std::overflow_error("GGUF shape overflow");
        n*=static_cast<size_t>(d);
    }
    return n;
}
GgufSpecs qwen4_gguf_specs(){
    GgufSpecs s;
    auto add=[&](std::string name,std::string type,std::vector<long long> shape,int layer){
        if(!s.emplace(std::move(name),GgufSpec{std::move(type),std::move(shape),layer}).second)
            throw std::logic_error("duplicate GGUF specification");
    };
    add("token_embd.weight","BF16",{248320,2048},-1);
    add("output.weight","BF16",{248320,2048},-2);
    add("output_hc_norm.weight","F32",{8192},-2);
    add("output_hc_down.weight","BF16",{256,8192},-2);
    add("output_hc_up.weight","BF16",{8192,256},-2);
    add("per_layer_token_embd.weight","BF16",{160003584,128},-3);
    for(int i=0;i<41;++i){
        const auto p="blk."+std::to_string(i)+".";
        auto b=[&](const std::string& n,std::vector<long long> shape){add(p+n,"BF16",std::move(shape),i);};
        auto f=[&](const std::string& n,std::vector<long long> shape){add(p+n,"F32",std::move(shape),i);};
        for(std::string hc:{"hc_attn_","hc_ffn_"}){
            f(hc+"norm.weight",{8192});
            b(hc+"down_inject.weight",{260,8192});
            b(hc+"up.weight",{8192,256});
        }
        b("ffn_gate_exps.weight",{256,512,2048});
        b("ffn_up_exps.weight",{256,512,2048});
        b("ffn_down_exps.weight",{256,2048,512});
        b("ffn_gate_shexp.weight",{512,2048});
        b("ffn_up_shexp.weight",{512,2048});
        b("ffn_down_shexp.weight",{2048,512});
        f("ffn_gate_inp.weight",{256,2048});
        f("ffn_gate_inp_shexp.weight",{1,2048});
        if(i%4==3||i==40){
            b("attn_q.weight",{8192,2048});
            b("attn_k.weight",{512,2048});b("attn_v.weight",{512,2048});
            b("attn_output.weight",{2048,4096});
            b("indexer.q_proj.weight",{512,2048});b("indexer.k_proj.weight",{128,2048});
            f("attn_q_norm.weight",{256});f("attn_k_norm.weight",{256});
            f("indexer.q_norm.weight",{128});f("indexer.k_norm.weight",{128});
        }else{
            b("attn_qkv_gate.weight",{12288,2048});
            b("ssm_beta_alpha.weight",{64,2048});
            f("ssm_conv1d.weight",{8192,4});f("ssm_a",{32});f("ssm_dt.bias",{32});
            f("ssm_norm.weight",{128});b("ssm_out.weight",{2048,4096});
        }
        if(i==1){
            b("ple_key.weight",{8192,2048});b("ple_value.weight",{2048,2048});
            f("ple_norm_key.weight",{8192});f("ple_norm_query.weight",{8192});
            f("ple_norm_conv.weight",{8192});b("ple_conv1d.weight",{8192,4});
        }
        if(i==40){
            b("nextn.eh_proj.weight",{2048,4096});
            f("nextn.enorm.weight",{2048});f("nextn.hnorm.weight",{8192});
            f("nextn.hc_head_norm.weight",{8192});
            b("nextn.hc_head_down.weight",{256,8192});
            b("nextn.hc_head_up.weight",{8192,256});
        }
    }
    return s;
}
GgufConfig validate_qwen4_gguf(const GgufWeights& weights){
    const auto& m=weights.model();
    auto expect=[&](const std::string& k,const std::string& expected){
        std::string value;if(!m.kv("qwen4exp."+k,&value)||value!=expected)
            throw std::runtime_error("unexpected GGUF metadata: "+k);
    };
    for(const auto& p:std::map<std::string,int>{{"block_count",41},{"context_length",1048576},
        {"embedding_length",2048},{"attention.head_count",16},{"attention.head_count_kv",2},
        {"attention.key_length",256},{"attention.value_length",256},{"expert_count",256},
        {"expert_used_count",8},{"expert_feed_forward_length",512},{"expert_shared_feed_forward_length",512},
        {"nextn_predict_layers",1},{"ssm.conv_kernel",4},{"ssm.state_size",128},{"ssm.group_count",16},
        {"ssm.time_step_rank",32},{"ssm.inner_size",4096},{"full_attention_interval",4},
        {"rope.dimension_count",64},{"hyper_connection.count",4},{"hyper_connection.low_rank",256},
        {"attention.indexer.head_count",4},{"attention.indexer.key_length",128},{"attention.indexer.top_k",2048},
        {"ple.ngram_size",3},{"ple.heads_per_ngram",8},{"ple.conv_kernel",4},
        {"ple.eos_token_id",248044},{"embedding_length_per_layer_input",128}})
        expect(p.first,std::to_string(p.second));
    auto arr=[&](const std::string& key,size_t n){
        std::vector<int64_t> a;
        if(!m.arr_i64("qwen4exp."+key,&a)||a.size()!=n)
            throw std::runtime_error("unexpected GGUF array: "+key);
        return a;
    };
    auto sections=arr("rope.dimension_sections",4);
    if(sections!=std::vector<int64_t>{11,11,10,0}||arr("ple.layers",1)[0]!=1)
        throw std::runtime_error("unexpected RoPE sections or Engram layer");
    std::string theta,eps;
    if(!m.kv("qwen4exp.rope.freq_base",&theta)||std::stod(theta)!=10000000.0||
       !m.kv("qwen4exp.attention.layer_norm_rms_epsilon",&eps)||std::abs(std::stod(eps)-1e-6)>1e-12)
        throw std::runtime_error("unexpected RoPE base or RMS epsilon");
    auto rec=arr("attention.recurrent_layers",41),ratio=arr("attention.compress_ratios",41);
    for(int i=0;i<41;++i){
        const bool sparse=i%4==3||i==40;
        if(rec[i]!=(sparse?0:1)||ratio[i]!=(sparse?4:0))throw std::runtime_error("unexpected mixer schedule");
    }
    GgufConfig config{};
    const auto mult=arr("ple.layer_multipliers",3),off=arr("ple.head_offsets",16),sizes=arr("ple.head_vocab_sizes",16);
    uint64_t end=0;
    for(size_t i=0;i<3;++i){
        if(mult[i]<=0)throw std::runtime_error("invalid Engram multiplier");
        config.multipliers[i]=static_cast<uint64_t>(mult[i]);
    }
    for(size_t i=0;i<16;++i){
        if(off[i]<0||static_cast<uint64_t>(off[i])!=end||sizes[i]<=0||
           static_cast<uint64_t>(sizes[i])>160003584-end)
            throw std::runtime_error("invalid Engram head range");
        config.offsets[i]=end;config.head_sizes[i]=static_cast<uint64_t>(sizes[i]);end+=config.head_sizes[i];
    }
    config.eos=248044;
    const auto specs=qwen4_gguf_specs();
    if(specs.size()!=m.tensors().size())throw std::runtime_error("unexpected Qwen4 GGUF tensor count");
    for(const auto& [name,s]:specs){
        const auto view=weights.get(name,s.dtype,s.shape);
        if(view.nbytes!=s.bytes())throw std::runtime_error("GGUF payload mismatch: "+name);
    }
    return config;
}
std::vector<StagePlan> plan_qwen4_gguf(const GgufSpecs& specs,const std::vector<size_t>& caps,
                                       size_t reserve,int context,bool mtp){
    if(caps.empty()||caps.size()>4||context<=0||context>1048576)
        throw std::invalid_argument("invalid pipeline dimensions");
    for(auto c:caps)if(c<=reserve)throw std::invalid_argument("insufficient stage reserve");
    std::array<size_t,41> layer{};
    size_t first=0,last=0;
    for(const auto& [name,s]:specs){
        (void)name;
        if(s.layer==-1)first+=s.bytes();
        else if(s.layer==-2)last+=s.bytes();
        else if(s.layer>=0&&s.layer<=40)layer[s.layer]+=s.bytes();
        else if(s.layer!=-3)throw std::invalid_argument("invalid tensor placement");
    }
    std::vector<StagePlan> best,current;
    long double best_score=std::numeric_limits<long double>::infinity();
    std::function<void(int,int,long double)> visit=[&](int gpu,int lo,long double score){
        if(gpu==static_cast<int>(caps.size())){
            if(lo==40&&score<best_score){best=current;best_score=score;}return;
        }
        const bool final=gpu+1==static_cast<int>(caps.size());
        for(int hi=lo+1;hi<=40-(static_cast<int>(caps.size())-gpu-1);++hi){
            if(final&&hi!=40)continue;
            StagePlan p{lo,hi,final&&mtp,0,0,0,0,reserve};
            if(gpu==0)p.weights+=first;
            if(final)p.weights+=last;
            auto sparse=[&]{p.kv+=size_t(context)*2*2*256*2;p.index+=size_t(context/4)*128*2+4*128*2;};
            for(int i=lo;i<hi;++i){
                p.weights+=layer[i];
                if(i%4==3)sparse();
                else p.state+=size_t(32)*128*128*4+size_t(3)*8192*4;
                if(i==1)p.state+=size_t(9)*8192*4;
            }
            if(p.mtp){p.weights+=layer[40];sparse();}
            const auto next=std::max(score,static_cast<long double>(p.total())/caps[gpu]);
            if(next>=best_score)continue;
            current.push_back(p);visit(gpu+1,hi,next);current.pop_back();
        }
    };
    visit(0,0,0);
    if(best.empty())throw std::runtime_error("no contiguous stage plan");
    return best; // caller checks total <= each actual free capacity
}
}
