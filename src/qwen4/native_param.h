#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__)
#define QE_PARAM_HD __host__ __device__
#else
#define QE_PARAM_HD
#endif
namespace qwen4 {
// Non-owning native BF16 or F32 parameter view. Never narrows FP32.
struct NativeParam {
    const uint16_t* bf16=nullptr;
    const float* fp32=nullptr;
    QE_PARAM_HD NativeParam()=default;
    QE_PARAM_HD NativeParam(std::nullptr_t){}
    QE_PARAM_HD NativeParam(const uint16_t* p):bf16(p){}
    QE_PARAM_HD NativeParam(const float* p):fp32(p){}
    QE_PARAM_HD explicit operator bool()const{return (bf16!=nullptr)!=(fp32!=nullptr);}
    QE_PARAM_HD NativeParam operator+(size_t n)const{
        if(fp32)return NativeParam(fp32+n);
        return NativeParam(bf16?bf16+n:nullptr);
    }
    QE_PARAM_HD float operator[](size_t i)const{
        if(fp32)return fp32[i];
        const uint32_t bits=static_cast<uint32_t>(bf16[i])<<16;
#if defined(__CUDA_ARCH__)
        return __uint_as_float(bits);
#else
        float f;std::memcpy(&f,&bits,sizeof(f));return f;
#endif
    }
};
}
#undef QE_PARAM_HD
