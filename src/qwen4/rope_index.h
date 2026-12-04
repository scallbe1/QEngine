#pragma once
#include "rope_index_reference.h"
#include <cuda_runtime_api.h>
namespace qwen4 {
// Caller-owned disjoint device buffers, current device, stream ordered.
// Native theta supplied explicitly. No automatic context extension.
void rope_apply(RopeSpec s,const float* x,float* y,cudaStream_t stream);
void index_query_prepare(RopeSpec s,const float* x,const uint16_t* w,float* y,
                         float eps,float offset,cudaStream_t stream);
void index_key_prepare(RopeSpec s,const uint16_t* raw,const uint16_t* w,uint16_t* y,
                       int block_rows,float eps,float offset,cudaStream_t stream);
}
