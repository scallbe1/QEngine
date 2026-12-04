#pragma once
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
namespace qwen4 {
// Opt-in, first-token diagnostic only. Never overwrite an earlier trace.
// Trace directory is created explicitly by the operator.
inline const char* trace_directory(){
    const char* p=std::getenv("QWEN4_TRACE_DIR");
    return p&&*p?p:nullptr;
}
inline void write_activation(const char* directory,const std::string& name,int occurrence,
                             const float* values,size_t count){
    if(!directory)return;
    if(!values||!count||occurrence<0||name.empty()||
       name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")!=std::string::npos)
        throw std::invalid_argument("invalid activation trace");
    const auto path=std::filesystem::path(directory)/(name+"."+std::to_string(occurrence)+".f32");
    auto* file=std::fopen(path.c_str(),"wbx");
    if(!file)throw std::runtime_error("cannot exclusively create activation trace: "+path.string());
    const bool written=std::fwrite(values,sizeof(float),count,file)==count;
    const int closed=std::fclose(file);
    if(!written||closed)throw std::runtime_error("failed writing activation trace: "+path.string());
}
}
