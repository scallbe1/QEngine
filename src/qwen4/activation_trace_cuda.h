#pragma once
#include "activation_trace.h"
#include <cuda_runtime_api.h>
#include <vector>
namespace qwen4 {
inline void trace_device_activation(const char* directory,const std::string& name,int occurrence,
                                    const float* values,size_t count,cudaStream_t stream){
    if(!directory)return;
    std::vector<float> host(count);
    auto check=[](cudaError_t e){
        if(e!=cudaSuccess)throw std::runtime_error(std::string("activation trace: ")+cudaGetErrorString(e));
    };
    check(cudaMemcpyAsync(host.data(),values,count*sizeof(float),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    write_activation(directory,name,occurrence,host.data(),count);
}
}
