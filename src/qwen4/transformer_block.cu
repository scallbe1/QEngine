#include "transformer_block.h"
#include "delta_components.h"
#include "activation_trace_cuda.h"
#include <cuda_runtime.h>
#include <string>

namespace qwen4 {
namespace {
void check(cudaError_t e,const char* op){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
bool valid_expert(ExpertWeights e){return e.gate&&e.up&&e.down;}
void validate(HcShape s,const BlockWeights& w,BlockScratch t,float* residual){
    s.validate();
    if(!w.router||w.experts.empty()||w.experts.size()>4096||
       w.topk<=0||static_cast<size_t>(w.topk)>w.experts.size()||
       w.intermediate<=0||w.intermediate>65536||
       (w.policy!=RoutingPolicy::normalized_topk&&w.policy!=RoutingPolicy::full_softmax)||
       !t.logits||!t.expert_mid||!t.expert_out||!t.output||
       (w.shared_gate&&!valid_expert(w.shared)))
        throw std::invalid_argument("invalid transformer MoE parameters");
    for(auto e:w.experts)if(!valid_expert(e))throw std::invalid_argument("invalid expert descriptor");
    validate_hc(s,w.mixer_hc,t.hc,residual,t.mixed,t.injection);
    validate_hc(s,w.moe_hc,t.hc,residual,t.mixed,t.injection);
    const float* p[]={residual,t.mixed,t.injection,t.output,t.logits,t.expert_mid,t.expert_out,
                     t.hc.normalized,t.hc.down,t.hc.latent,t.hc.gates};
    for(size_t i=0;i<11;++i)for(size_t j=0;j<i;++j)
        if(p[i]==p[j])throw std::invalid_argument("aliased block scratch");
}
void moe_forward(HcShape s,const BlockWeights& w,BlockScratch t,cudaStream_t stream){
    const int n=static_cast<int>(w.experts.size());
    delta_projection(w.router,t.mixed,t.logits,n,s.hidden,stream);
    if(w.shared_gate)delta_projection(w.shared_gate,t.mixed,t.logits+n,1,s.hidden,stream);
    std::vector<float> logits(n);
    float shared=0.f;
    check(cudaMemcpyAsync(logits.data(),t.logits,n*sizeof(float),cudaMemcpyDeviceToHost,stream),"router readback");
    if(w.shared_gate)check(cudaMemcpyAsync(&shared,t.logits+n,sizeof(float),cudaMemcpyDeviceToHost,stream),"shared gate readback");
    check(cudaStreamSynchronize(stream),"router sync");
    const auto route=route_logits(logits,w.topk,w.policy);
    std::vector<SelectedExpert> selected;
    for(auto e:route)selected.push_back({w.experts[e.id],e.weight});
    if(w.shared_gate)selected.push_back({w.shared,shared_gate_sigmoid(shared)});
    bf16_moe_selected(selected,t.mixed,t.expert_mid,t.expert_out,t.output,
                      s.hidden,w.intermediate,stream);
}
template<typename Mixer>
void execute(HcShape s,const BlockWeights& w,BlockScratch t,BlockProgress& progress,
             int position,float* residual,cudaStream_t stream,const BlockEngram* engram,Mixer mixer){
    validate(s,w,t,residual);
    if(engram&&(!engram->table||engram->shape.hidden!=s.hidden||engram->shape.branches!=s.branches))
        throw std::invalid_argument("Engram block shape mismatch");
    const char* trace=t.trace_layer>=0?trace_directory_at(position):nullptr;
    const auto suffix="-"+std::to_string(t.trace_layer);
    run_block_schedule(progress,position,
        [&](int phase){
            if(phase==0&&engram){
                engram_gather_apply(*engram->table,engram->ids,engram->shape,
                    engram->weights,engram->scratch,engram->embedding,residual,engram->history,stream);
                if(trace){
                    trace_device_activation(trace,"ple_embd",0,engram->scratch.embedding,engram->shape.embedding,stream);
                    trace_device_activation(trace,"ple_gated_value"+suffix,0,engram->scratch.gated,engram->shape.width(),stream);
                }
            }
            hc_read(s,phase?w.moe_hc:w.mixer_hc,t.hc,residual,t.mixed,t.injection,stream);
            if(trace)trace_device_activation(trace,"hc_mixed"+suffix,phase,t.mixed,s.hidden,stream);
        },
        [&]{mixer();if(trace)trace_device_activation(trace,(t.trace_layer%4==3?"attn_output":"linear_attn_out")+suffix,0,t.output,s.hidden,stream);},
        [&]{hc_write(s,residual,t.injection,t.output,stream);},
        [&]{moe_forward(s,w,t,stream);if(trace)trace_device_activation(trace,"ffn_out"+suffix,0,t.output,s.hidden,stream);},
        [&]{
            std::vector<float> host(s.width());
            check(cudaMemcpyAsync(host.data(),residual,host.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"block residual readback");
            check(cudaStreamSynchronize(stream),"block sync");
            for(float x:host)if(!std::isfinite(x))throw std::runtime_error("nonfinite transformer residual");
            if(trace)write_activation(trace,"l_last"+suffix,0,host.data(),host.size());
        });
}
}
void transformer_block(HcShape s,const BlockWeights& w,BlockScratch t,
                       DeltaBlockMixer m,BlockProgress& progress,int position,
                       float* residual,cudaStream_t stream,const BlockEngram* engram){
    if(m.shape.hidden!=s.hidden)throw std::invalid_argument("DeltaNet block width mismatch");
    execute(s,w,t,progress,position,residual,stream,engram,[&]{
        delta_forward(m.shape,m.weights,m.scratch,t.mixed,m.history,m.state,t.output,m.epsilon,stream);
    });
}
void transformer_block(HcShape s,const BlockWeights& w,BlockScratch t,
                       SparseBlockMixer m,BlockProgress& progress,int position,
                       float* residual,cudaStream_t stream,const BlockEngram* engram){
    if(m.shape.hidden!=s.hidden||!m.cache||m.cache->view(m.layer).committed_rows!=position)
        throw std::invalid_argument("sparse block width or position mismatch");
    execute(s,w,t,progress,position,residual,stream,engram,[&]{
        sparse_forward(m.shape,m.weights,m.scratch,m.index,*m.cache,m.layer,t.mixed,t.output,stream);
    });
}
}
