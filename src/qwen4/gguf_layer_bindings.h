#pragma once
#include "gguf_stage_weights.h"
#include "transformer_block.h"
#include "token_io.h"
namespace qwen4 {
// These are non-owning GPU views. Stage owner must outlive every descriptor.
inline std::string gguf_layer_prefix(int layer){
    if(layer<0||layer>40)throw std::invalid_argument("invalid GGUF block");
    return "blk."+std::to_string(layer)+".";
}
inline HcShape gguf_hc_shape(){return {2048,4,256,1e-6f,0.f,false};}
inline HcWeights gguf_hc_weights(const GgufStageWeights& w,const std::string& p,bool inject){
    return {w.f32(p+"norm.weight",0,8192),
            w.bf16(p+(inject?"down_inject.weight":"down.weight"),0,size_t(inject?260:256)*8192),
            w.bf16(p+"up.weight",0,size_t(8192)*256)};
}
inline BlockWeights gguf_block_weights(const GgufStageWeights& w,int layer){
    const auto p=gguf_layer_prefix(layer);
    BlockWeights b{};
    b.mixer_hc=gguf_hc_weights(w,p+"hc_attn_",true);
    b.moe_hc=gguf_hc_weights(w,p+"hc_ffn_",true);
    b.router=w.f32(p+"ffn_gate_inp.weight",0,size_t(256)*2048);
    b.shared_gate=w.f32(p+"ffn_gate_inp_shexp.weight",0,2048);
    const size_t n=size_t(512)*2048;
    b.experts.reserve(256);
    for(int i=0;i<256;++i)b.experts.push_back({
        w.bf16(p+"ffn_gate_exps.weight",size_t(i)*n,n),
        w.bf16(p+"ffn_up_exps.weight",size_t(i)*n,n),
        w.bf16(p+"ffn_down_exps.weight",size_t(i)*n,n)});
    b.shared={w.bf16(p+"ffn_gate_shexp.weight",0,n),w.bf16(p+"ffn_up_shexp.weight",0,n),
              w.bf16(p+"ffn_down_shexp.weight",0,n)};
    b.topk=8;b.intermediate=512;b.policy=RoutingPolicy::normalized_topk;
    return b;
}
inline DeltaForwardShape gguf_delta_shape(){return {2048,{16,32,128,128,DeltaHeadLayout::cyclic}};}
inline DeltaForwardWeights gguf_delta_weights(const GgufStageWeights& w,int layer){
    const auto p=gguf_layer_prefix(layer);
    return {w.bf16(p+"attn_qkv_gate.weight",0,size_t(8192)*2048),
            w.f32(p+"ssm_conv1d.weight",0,8192*4),
            w.bf16(p+"ssm_beta_alpha.weight",32*2048,32*2048),
            w.bf16(p+"ssm_beta_alpha.weight",0,32*2048),
            w.bf16(p+"attn_qkv_gate.weight",size_t(8192)*2048,size_t(4096)*2048),
            w.f32(p+"ssm_norm.weight",0,128),
            w.bf16(p+"ssm_out.weight",0,size_t(2048)*4096),
            w.f32(p+"ssm_a",0,32),w.f32(p+"ssm_dt.bias",0,32)};
}
inline SparseForwardShape gguf_sparse_shape(){
    return {2048,16,2,256,64,4,128,64,4,512,1e7,1e-6f,0.f,IndexTies::exact_budget};
}
inline SparseForwardWeights gguf_sparse_weights(const GgufStageWeights& w,int layer){
    const auto p=gguf_layer_prefix(layer);
    return {w.bf16(p+"attn_q.weight.query",0,size_t(4096)*2048),
            w.bf16(p+"attn_k.weight",0,512*2048),w.bf16(p+"attn_v.weight",0,512*2048),
            w.bf16(p+"attn_q.weight.gate",0,size_t(4096)*2048),
            w.bf16(p+"attn_output.weight",0,size_t(2048)*4096),
            w.bf16(p+"indexer.q_proj.weight",0,512*2048),w.bf16(p+"indexer.k_proj.weight",0,128*2048),
            w.f32(p+"attn_q_norm.weight",0,256),w.f32(p+"attn_k_norm.weight",0,256),
            w.f32(p+"indexer.q_norm.weight",0,128),w.f32(p+"indexer.k_norm.weight",0,128)};
}
inline EngramWeights gguf_engram_weights(const GgufStageWeights& w){
    const std::string p="blk.1.ple_";
    return {w.bf16(p+"key.weight",0,size_t(8192)*2048),w.bf16(p+"value.weight",0,size_t(2048)*2048),
            w.f32(p+"norm_key.weight",0,8192),w.f32(p+"norm_query.weight",0,8192),
            w.f32(p+"norm_conv.weight",0,8192),w.bf16(p+"conv1d.weight",0,8192*4)};
}
inline EngramShape gguf_engram_shape(){return {2048,4,2048,4,3,1e-6f,0.f,true};}
inline TokenShape gguf_token_shape(){return {2048,4,248320};}
}
