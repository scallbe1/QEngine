#include "token_io.h"
#include "delta_components.h"
#include <cuda_runtime.h>
#include <string>
namespace qwen4 {
namespace {
__global__ void embed_kernel(TokenShape s,const uint16_t* row,float* residual){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=s.hidden)return;
    const float x=__uint_as_float(static_cast<unsigned>(row[j])<<16);
    for(int b=0;b<s.branches;++b)residual[b*s.hidden+j]=x;
}
}
void embed_token(TokenShape s,const uint16_t* table,int token,float* residual,cudaStream_t stream){
    s.validate();
    if(!table||!residual||token<0||token>=s.vocab)
        throw std::invalid_argument("invalid token embedding");
    embed_kernel<<<(s.hidden+255)/256,256,0,stream>>>(s,table+static_cast<size_t>(token)*s.hidden,residual);
    const auto e=cudaGetLastError();
    if(e!=cudaSuccess)throw std::runtime_error(std::string("token embedding: ")+cudaGetErrorString(e));
}
void vocabulary_logits(TokenShape s,const uint16_t* head,int first,int count,
                       const float* mixed,float* logits,cudaStream_t stream){
    validate_vocab_slice(s,first,count);
    if(!head||!mixed||!logits||mixed==logits)
        throw std::invalid_argument("invalid vocabulary buffers");
    delta_projection(head+static_cast<size_t>(first)*s.hidden,mixed,logits,count,s.hidden,stream);
}
void token_logits(TokenShape s,HcShape hc,HcWeights weights,HcScratch scratch,
                  const float* residual,float* mixed,const uint16_t* head,
                  int first,int count,float* logits,cudaStream_t stream){
    validate_vocab_slice(s,first,count);
    if(hc.hidden!=s.hidden||hc.branches!=s.branches||!head||!logits||logits==mixed||logits==residual)
        throw std::invalid_argument("invalid output head");
    hc_read(hc,weights,scratch,residual,mixed,nullptr,stream,false);
    vocabulary_logits(s,head,first,count,mixed,logits,stream);
}
}
