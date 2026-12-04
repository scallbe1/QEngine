#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include "native_param.h"

namespace qwen4 {
// All buffers are disjoint, on the current CUDA device, and remain valid
// until stream completion. Caller supplies finite inputs and nonpositive A.
// No allocation/synchronization, BF16 weights widened only for arithmetic.
void delta_projection(NativeParam w,const float* x,float* y,
                      int rows,int cols,cudaStream_t stream);
void delta_conv(NativeParam w,const float* x,float* history,float* y,
                int channels,cudaStream_t stream);
void delta_qk(const float* q,const float* k,float* qo,float* ko,
              int heads,int dim,float eps,cudaStream_t stream);
void delta_gates(const float* a,const float* b,const float* A,const float* dt,
                 float* decay,float* beta,int heads,cudaStream_t stream);
} // namespace qwen4
