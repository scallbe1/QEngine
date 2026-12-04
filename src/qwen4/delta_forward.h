#pragma once
#include "delta_forward_reference.h"
#include <cuda_runtime_api.h>

namespace qwen4 {
// Single committed token. All buffers on current GPU, disjoint and sized
// according to shape; caller initializes state/history. Scratch sizes:
// proj/conv=channels; a/b/decay/beta=value_heads; z/rec/gated=v;
// q/k=qk. History=3*channels; state=value_heads*key_dim*value_dim.
// Weights qkv [channels,hidden], conv [channels,4], a/b [heads,hidden],
// z [v,hidden], norm [value_dim], out [hidden,v]; A/dt [heads] FP32.
// Finite input and valid gate parameters required. No rollback after launch
// failure or speculative rejection; caller must discard affected state.
void delta_forward(DeltaForwardShape s,DeltaForwardWeights w,DeltaForwardScratch t,
                   const float* input,float* history,float* state,float* output,
                   float eps,cudaStream_t stream);
} // namespace qwen4
