#include "gguf_stage_weights.h"
#include <limits>
#include <set>
#include <stdexcept>
namespace qwen4 {
std::vector<std::string> stage_tensor_names(const GgufSpecs& specs,const StagePlan& p){
    if(p.first<0||p.last>40||p.first>=p.last||(p.mtp&&p.last!=40))
        throw std::invalid_argument("invalid stage range");
    std::vector<std::string> names;
    size_t bytes=0;
    for(const auto& [name,s]:specs){
        if((s.layer>=p.first&&s.layer<p.last)||(s.layer==40&&p.mtp)||
           (s.layer==-1&&p.first==0)||(s.layer==-2&&p.last==40)){
            if(s.bytes()>std::numeric_limits<size_t>::max()-bytes)throw std::overflow_error("stage bytes");
            names.push_back(name);bytes+=s.bytes();
        }
    }
    if(bytes!=p.weights)throw std::runtime_error("stage tensor accounting mismatch");
    return names;
}
GgufStageWeights::GgufStageWeights(DeviceBackend& backend,int device,size_t budget,const GgufWeights& source,
                                  const GgufSpecs& specs,const std::vector<std::string>& names,int heads,int dim)
    :backend_(backend),device_(device){
    if(device<0||names.empty()||heads<=0||heads>256||dim<=0||dim>4096)
        throw std::invalid_argument("invalid stage request");
    struct Entry{std::string name;TensorInfo info;bool split;};
    std::vector<Entry> entries;
    std::set<std::string> unique,outputs;
    size_t total=0;
    const std::string suffix=".attn_q.weight";
    for(const auto& name:names){
        if(!unique.insert(name).second)throw std::runtime_error("duplicate stage tensor");
        const auto& s=specs.at(name);
        if(s.layer==-3)throw std::runtime_error("Engram table must remain on host");
        auto t=source.get(name,s.dtype,s.shape);
        if(t.nbytes!=s.bytes()||t.nbytes>budget-total)throw std::runtime_error("stage weight budget exceeded");
        total+=t.nbytes;
        const bool split=name.size()>=suffix.size()&&name.compare(name.size()-suffix.size(),suffix.size(),suffix)==0;
        if(split){
            if(t.dtype!="BF16"||t.shape.size()!=2||t.shape[0]!=2LL*heads*dim)
                throw std::runtime_error("invalid interleaved query/gate matrix");
            if(!outputs.insert(name+".query").second||!outputs.insert(name+".gate").second)
                throw std::runtime_error("duplicate stage output");
        }else if(!outputs.insert(name).second)throw std::runtime_error("duplicate stage output");
        entries.push_back({name,std::move(t),split});
    }
    allocations_.reserve(entries.size());
    try{
        for(const auto& e:entries){
            const auto& t=e.info;
            auto* p=static_cast<unsigned char*>(backend_.allocate(device_,t.nbytes));
            if(!p)throw std::runtime_error("stage allocation returned null");
            allocations_.push_back(p);
            if(e.split){
                const size_t block=t.nbytes/(2*static_cast<size_t>(heads)),half=t.nbytes/2;
                for(int h=0;h<heads;++h){
                    backend_.upload(device_,p+size_t(h)*block,t.data+size_t(2*h)*block,block);
                    backend_.upload(device_,p+half+size_t(h)*block,t.data+size_t(2*h+1)*block,block);
                }
                views_.emplace(e.name+".query",GgufStageView{{p,half,device_},"BF16"});
                views_.emplace(e.name+".gate",GgufStageView{{p+half,half,device_},"BF16"});
            }else{
                backend_.upload(device_,p,t.data,t.nbytes);
                views_.emplace(e.name,GgufStageView{{p,t.nbytes,device_},t.dtype});
            }
        }
        used_=total;
    }catch(...){release();throw;}
}
GgufStageWeights::~GgufStageWeights(){release();}
void GgufStageWeights::release()noexcept{
    for(auto it=allocations_.rbegin();it!=allocations_.rend();++it)backend_.release(device_,*it);
    allocations_.clear();
}
const GgufStageView& GgufStageWeights::view(const std::string& name)const{
    auto it=views_.find(name);
    if(it==views_.end())throw std::runtime_error("missing stage tensor: "+name);
    return it->second;
}
template<class T>const T* span(const GgufStageView& v,const char* dtype,size_t offset,size_t count){
    const size_t n=v.device.bytes/sizeof(T);
    if(v.dtype!=dtype||!count||offset>n||count>n-offset)
        throw std::runtime_error("invalid staged tensor span");
    return static_cast<const T*>(v.device.data)+offset;
}
const uint16_t* GgufStageWeights::bf16(const std::string& name,size_t offset,size_t count)const{
    return span<uint16_t>(view(name),"BF16",offset,count);
}
const float* GgufStageWeights::f32(const std::string& name,size_t offset,size_t count)const{
    return span<float>(view(name),"F32",offset,count);
}
}
