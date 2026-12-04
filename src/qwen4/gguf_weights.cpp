#include "gguf_weights.h"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
namespace qwen4 {
GgufWeights::GgufWeights(const std::filesystem::path& directory){
    std::string err;
    if(!model_.open_dir(directory.string(),&err))throw std::runtime_error(err);
    const auto& files=model_.files();
    if(files.empty()||files.size()!=static_cast<size_t>(files[0].split_count))
        throw std::runtime_error("incomplete GGUF split set");
    std::set<int> nos;
    for(const auto& f:files){
        if(f.split_no<0||f.split_no>=f.split_count||!nos.insert(f.split_no).second||
           f.split_count!=files[0].split_count)
            throw std::runtime_error("invalid GGUF split numbering");
        const auto arch=f.kv.find("general.architecture");
        if(arch!=f.kv.end()&&arch->second!="qwen4exp")
            throw std::runtime_error("inconsistent GGUF architecture");
    }
    std::string arch;
    if(!model_.kv("general.architecture",&arch)||arch!="qwen4exp")
        throw std::runtime_error("expected qwen4exp GGUF");
    std::string declared;
    if(files.size()>1&&(!model_.kv("split.tensors.count",&declared)||
       declared!=std::to_string(model_.tensors().size())))
        throw std::runtime_error("GGUF split tensor count mismatch");
    std::vector<std::vector<std::pair<uint64_t,uint64_t>>> spans(files.size());
    for(const auto& t:model_.tensors()){
        if(t.name.empty()||!t.sized||!t.data||!t.nbytes||(t.type!=0&&t.type!=30))
            throw std::runtime_error("unsupported or unsized native GGUF tensor: "+t.name);
        if(t.file<0||static_cast<size_t>(t.file)>=files.size())
            throw std::runtime_error("invalid GGUF tensor file");
        if(t.nbytes>std::numeric_limits<size_t>::max()-payload_bytes_)
            throw std::overflow_error("GGUF payload size overflow");
        payload_bytes_+=t.nbytes;
        spans[t.file].emplace_back(t.offset,t.offset+t.nbytes);
    }
    for(auto& list:spans){
        std::sort(list.begin(),list.end());
        uint64_t end=0;
        for(auto span:list){
            if(span.first<end)throw std::runtime_error("overlapping GGUF tensor ranges");
            end=span.second;
        }
    }
}
TensorInfo GgufWeights::get(const std::string& name,const std::string& dtype,
                            const std::vector<long long>& logical_shape) const{
    const auto* t=model_.find(name);
    if(!t)throw std::runtime_error("missing GGUF tensor: "+name);
    const std::string actual=t->type==30?"BF16":"F32";
    std::vector<long long> shape;
    for(auto it=t->ne.rbegin();it!=t->ne.rend();++it){
        if(*it>static_cast<uint64_t>(std::numeric_limits<long long>::max()))
            throw std::runtime_error("GGUF dimension overflow");
        shape.push_back(static_cast<long long>(*it));
    }
    if(actual!=dtype||shape!=logical_shape)
        throw std::runtime_error("GGUF dtype or logical shape mismatch: "+name);
    return {actual,shape,reinterpret_cast<const char*>(t->data),static_cast<size_t>(t->nbytes)};
}
}
