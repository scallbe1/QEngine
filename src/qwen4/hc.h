#pragma once
#include "hc_reference.h"
#include <cuda_runtime_api.h>

namespace qwen4 {
// Caller-owned disjoint device buffers on current GPU. Scratch lengths:
// normalized/gates=width, down=rank+branches, latent=rank.
// residual=width, mixed/output=hidden, injection=branches.
// Stream-ordered; no internal allocation or synchronization.
// hc_write does not clear output and commits residual immediately.
void hc_read(HcShape s,HcWeights w,HcScratch t,const float* residual,
             float* mixed,float* injection,cudaStream_t stream,bool inject=true);
void hc_write(HcShape s,float* residual,const float* injection,
              const float* output,cudaStream_t stream);
}
