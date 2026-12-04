#pragma once
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
namespace qwen4 {
// Opt-in, one selected token diagnostic. Never overwrite an earlier trace.
// Trace directory is created explicitly by the operator.
inline const char* trace_directory(){
    const char* p=std::getenv("QWEN4_TRACE_DIR");
    return p&&*p?p:nullptr;
}
inline int parse_trace_position(const char* value){
    if(!value||!*value)return 0;
    int n=0;
    for(const char* p=value;*p;++p){
        if(*p<'0'||*p>'9'||n>(1048575-(*p-'0'))/10)
            throw std::invalid_argument("invalid QWEN4_TRACE_POSITION");
        n=n*10+(*p-'0');
    }
    return n;
}
inline const char* trace_directory_at(int position){
    const char* dir=trace_directory();
    return dir&&position==parse_trace_position(std::getenv("QWEN4_TRACE_POSITION"))?dir:nullptr;
}
// Match exact graph labels only, not scheduler-generated decorated aliases
// such as "hc_mixed-0 (view)". Aliases can represent different operations
// and must not advance the occurrence counter for the original label.
inline bool reference_trace_name(const std::string& name){
    if(name=="hc_init"||name=="result_norm"||name=="ple_embd")return true;
    for(const std::string prefix:{"hc_mixed-","linear_attn_out-","attn_output-","ffn_out-","l_last-","ple_gated_value-"}){
        if(name.rfind(prefix,0)!=0)continue;
        const auto suffix=name.substr(prefix.size());
        if(suffix.empty()||suffix.size()>2)return false;
        int layer=0;
        for(char ch:suffix){
            if(ch<'0'||ch>'9')return false;
            layer=layer*10+ch-'0';
        }
        return layer<40&&suffix==std::to_string(layer);
    }
    return false;
}
inline void write_activation(const char* directory,const std::string& name,int occurrence,
                             const float* values,size_t count){
    if(!directory)return;
    if(!values||!count||occurrence<0||name.empty()||
       name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")!=std::string::npos)
        throw std::invalid_argument("invalid activation trace: "+name);
    const auto path=std::filesystem::path(directory)/(name+"."+std::to_string(occurrence)+".f32");
    auto* file=std::fopen(path.c_str(),"wbx");
    if(!file)throw std::runtime_error("cannot exclusively create activation trace: "+path.string());
    const bool written=std::fwrite(values,sizeof(float),count,file)==count;
    const int closed=std::fclose(file);
    if(!written||closed)throw std::runtime_error("failed writing activation trace: "+path.string());
}
}
