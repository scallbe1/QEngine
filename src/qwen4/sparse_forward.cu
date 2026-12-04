#include "sparse_forward.h"
#include "delta_components.h"
#include "rope_index.h"
#include "sparse_index.h"
#include "selected_attention.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>

namespace qwen4 {
namespace {
void check(cudaError_t e,const char* op){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
__global__ void convert(const float* x,uint16_t* y,int n,Kv16 format){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(format==Kv16::fp16)y[i]=__half_as_ushort(__float2half_rn(x[i]));
    else{
        unsigned u=__float_as_uint(x[i]);
        y[i]=static_cast<uint16_t>((u&0x7fffffffU)>0x7f800000U?
            (u>>16)|0x40U:(u+0x7fffU+((u>>16)&1U))>>16);
    }
}
__global__ void gate_output(const float* x,const float* gate,float* y,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){const float g=gate[i],e=expf(-fabsf(g));y[i]=x[i]*(g>=0?1.f/(1.f+e):e/(1.f+e));}
}
void cast(const float* x,uint16_t* y,int n,Kv16 f,cudaStream_t stream){
    convert<<<(n+255)/256,256,0,stream>>>(x,y,n,f);check(cudaGetLastError(),"KV conversion");
}
}
void sparse_forward(SparseForwardShape s,SparseForwardWeights w,SparseForwardScratch t,
                    SparseIndexState idx,KvCache& cache,int layer,
                    const float* input,float* output,cudaStream_t stream){
    const auto cv=cache.view(layer);
    const int p=cv.committed_rows;
    s.validate(p);
    int device=-1;check(cudaGetDevice(&device),"current device");
    if(device!=cache.device()||p>=cv.capacity||cv.heads!=s.kv_heads||cv.dim!=s.dim||
       !input||!output||input==output||!w.q||!w.k||!w.v||!w.gate||!w.out||
       !w.iq||!w.ik||!w.qnorm||!w.knorm||!w.iqnorm||!w.iknorm||
       !t.q||!t.k||!t.v||!t.gate||!t.qr||!t.kr||!t.iq||!t.ik||!t.iqr||
       !t.k16||!t.v16||!t.attention||!t.weighted||!t.ids||!t.probabilities||
       !idx.raw_ring||idx.raw_elements<static_cast<size_t>(s.block_rows)*s.index_dim||
       idx.pooled_elements<static_cast<size_t>(cv.capacity/s.block_rows)*s.index_dim||
       (cv.capacity>=s.block_rows&&!idx.pooled))
        throw std::invalid_argument("invalid sparse mixer buffers or cache");
    const int qn=s.query_heads*s.dim,kn=s.kv_heads*s.dim;
    const IndexShape is{s.index_heads,s.index_dim,s.block_rows,s.top_blocks,p};
    const int blocks=is.complete_blocks();
    if(blocks&&!t.scores)throw std::invalid_argument("missing index scores");
    delta_projection(w.q,input,t.q,qn,s.hidden,stream);
    delta_projection(w.k,input,t.k,kn,s.hidden,stream);
    delta_projection(w.v,input,t.v,kn,s.hidden,stream);
    delta_projection(w.gate,input,t.gate,qn,s.hidden,stream);
    delta_projection(w.iq,input,t.iq,s.index_heads*s.index_dim,s.hidden,stream);
    delta_projection(w.ik,input,t.ik,s.index_dim,s.hidden,stream);
    const RopeSpec rs{s.dim,s.rotary,p,s.theta},ir{s.index_dim,s.index_rotary,p,s.theta};
    for(int h=0;h<s.query_heads;++h)
        index_query_prepare(rs,t.q+h*s.dim,w.qnorm,t.qr+h*s.dim,s.epsilon,s.norm_offset,stream);
    for(int h=0;h<s.kv_heads;++h)
        index_query_prepare(rs,t.k+h*s.dim,w.knorm,t.kr+h*s.dim,s.epsilon,s.norm_offset,stream);
    for(int h=0;h<s.index_heads;++h)
        index_query_prepare(ir,t.iq+h*s.index_dim,w.iqnorm,t.iqr+h*s.index_dim,s.epsilon,s.norm_offset,stream);
    cast(t.ik,idx.raw_ring+(p%s.block_rows)*s.index_dim,s.index_dim,Kv16::bf16,stream);
    if((p+1)%s.block_rows==0){
        auto start=ir;start.position=p+1-s.block_rows;
        index_key_prepare(start,idx.raw_ring,w.iknorm,idx.pooled+static_cast<size_t>(blocks-1)*s.index_dim,
                          s.block_rows,s.epsilon,s.norm_offset,stream);
    }
    std::vector<float> scores(blocks);
    if(blocks){
        index_scores(is,t.iqr,idx.pooled,t.scores,stream);
        check(cudaMemcpyAsync(scores.data(),t.scores,scores.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"index readback");
    }
    cast(t.kr,t.k16,kn,cv.format,stream);cast(t.v,t.v16,kn,cv.format,stream);
    check(cudaStreamSynchronize(stream),"sparse preparation");
    const auto rows=index_select(is,scores,s.ties);
    const auto ids=repeat_selected_rows(rows,s.query_heads,p,t.selection_capacity);
    cache.append_device(layer,p,cv.format,t.k16,t.v16,kn);
    try{
        check(cudaMemcpyAsync(t.ids,ids.data(),ids.size()*sizeof(int),cudaMemcpyHostToDevice,stream),"index upload");
        const auto live=cache.view(layer);
        selected_attention({s.query_heads,s.kv_heads,s.dim,live.committed_rows,
                           static_cast<int>(rows.size()),p},live.format,t.qr,live.keys,live.values,
                           t.ids,t.probabilities,t.attention,1.f/std::sqrt(static_cast<float>(s.dim)),stream);
        gate_output<<<(qn+255)/256,256,0,stream>>>(t.attention,t.gate,t.weighted,qn);
        check(cudaGetLastError(),"sparse output gate");
        delta_projection(w.out,t.weighted,output,s.hidden,qn,stream);
        std::vector<float> result(s.hidden);
        check(cudaMemcpyAsync(result.data(),output,result.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"sparse output validation");
        check(cudaStreamSynchronize(stream),"sparse forward");
        for(float x:result)if(!std::isfinite(x))throw std::runtime_error("nonfinite sparse output");
    }catch(...){
        cudaStreamSynchronize(stream);
        cache.truncate_layer(layer,p);
        throw;
    }
}
} // namespace qwen4
