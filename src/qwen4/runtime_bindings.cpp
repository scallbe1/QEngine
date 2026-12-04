#include "runtime_bindings.h"
#include "bf16_expert_reference.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>

namespace qwen4 {
namespace {
size_t integer(const Json& j){
    if(j.type!=Json::Num||!std::isfinite(j.num)||j.num<0||j.num>9007199254740991.0||
       std::floor(j.num)!=j.num||j.num>=static_cast<double>(std::numeric_limits<size_t>::max()))
        throw std::runtime_error("invalid manifest integer");
    return static_cast<size_t>(j.num);
}
std::string str(const Json& j){
    if(j.type!=Json::Str||j.str.empty())throw std::runtime_error("invalid manifest string");
    return j.str;
}
size_t plus(size_t a,size_t b){
    if(b>std::numeric_limits<size_t>::max()-a)throw std::overflow_error("staging size overflow");
    return a+b;
}
size_t times(size_t a,size_t b){
    if(b&&a>std::numeric_limits<size_t>::max()/b)throw std::overflow_error("staging size overflow");
    return a*b;
}
bool ends(const std::string& s,const std::string& suffix){
    return s.size()>=suffix.size()&&s.compare(s.size()-suffix.size(),suffix.size(),suffix)==0;
}
}
RuntimeBindings::RuntimeBindings(const NativeWeights& source,const std::filesystem::path& manifest):source_(source){
    std::ifstream in(manifest,std::ios::binary);
    if(!in)throw std::runtime_error("cannot open binding manifest");
    const std::string bytes((std::istreambuf_iterator<char>(in)),{});
    const auto root=Json::parse(bytes);
    if(root.type!=Json::Obj||integer(root["schema_version"])!=1||
       str(root["candidate_layout"])!="upstream-flash-next"||
       root["validated_trunk_headers"].type!=Json::Bool||!root["validated_trunk_headers"].b||
       root["errors"].type!=Json::Arr||!root["errors"].arr.empty())
        throw std::runtime_error("binding manifest did not pass header validation");
    const auto& map=root["bindings"];
    if(map.type!=Json::Obj||map.obj.empty()||integer(root["required_roles"])!=map.obj.size())
        throw std::runtime_error("incomplete binding manifest");
    const std::set<std::string> layouts={"direct","flatten_branches","append_rows_to_down",
        "explicit_tied_embedding","split_per_head_q_then_gate","split_index_queries_then_key",
        "flatten_unit_axis","widen_then_negative_exp","widen_fp32","expert_major_gate_then_up","expert_major"};
    std::map<std::string,size_t> unique;
    for(const auto& [name,j]:map.obj){
        if(name.empty()||str(j["dtype"])!="BF16")throw std::runtime_error("non-BF16 binding role");
        BindingRole r{str(j["tensor"]),str(j["layout"]),{},integer(j["bytes"])};
        if(!layouts.count(r.layout)||j["shape"].type!=Json::Arr||j["shape"].arr.empty()||!r.bytes)
            throw std::runtime_error("invalid binding layout or shape");
        for(const auto& dim:j["shape"].arr){
            const size_t n=integer(dim);
            if(!n)throw std::runtime_error("zero binding dimension");
            r.shape.push_back(static_cast<long long>(n));
        }
        const auto& actual=source.bf16(r.tensor,r.shape);
        if(actual.nbytes!=r.bytes)throw std::runtime_error("manifest byte mismatch: "+name);
        unique.emplace(r.tensor,r.bytes);
        roles_.emplace(name,std::move(r));
    }
    size_t total=0;for(const auto& p:unique)total=plus(total,p.second);
    if(total!=integer(root["bound_source_bytes"]))throw std::runtime_error("manifest source byte mismatch");
}
const BindingRole& RuntimeBindings::role(const std::string& name) const{
    const auto it=roles_.find(name);
    if(it==roles_.end())throw std::runtime_error("unknown binding role: "+name);
    return it->second;
}
std::vector<StageRequest> stage_requests(const RuntimeBindings& b,const std::vector<std::string>& roles,
                                         int qheads,int hd,int iheads,int id){
    if(qheads<=0||qheads>256||hd<=0||hd>4096||iheads<=0||iheads>32||id<=0||id>4096)
        throw std::invalid_argument("invalid staging head dimensions");
    const std::set<std::string> chosen(roles.begin(),roles.end());
    if(chosen.size()!=roles.size()||chosen.empty())throw std::invalid_argument("duplicate or empty stage roles");
    std::vector<StageRequest> out;
    for(const auto& name:roles){
        const auto& r=b.role(name);
        const size_t n=r.bytes/2;
        if(r.layout=="append_rows_to_down"){
            if(!ends(name,".inject")||!chosen.count(name.substr(0,name.size()-7)+".down"))
                throw std::runtime_error("injection must be staged with HC down");
            continue;
        }
        if(r.layout=="split_per_head_q_then_gate"){
            if(!ends(name,".q_gate")||r.shape.size()!=2||r.shape[0]!=2LL*qheads*hd)
                throw std::runtime_error("invalid interleaved Q/gate shape");
            const size_t block=times(hd,static_cast<size_t>(r.shape[1]));
            const auto prefix=name.substr(0,name.size()-7);
            StageRequest q{prefix+".q",{}},gate{prefix+".gate",{}};
            for(int h=0;h<qheads;++h){
                q.spans.push_back({name,2*static_cast<size_t>(h)*block,block});
                gate.spans.push_back({name,(2*static_cast<size_t>(h)+1)*block,block});
            }
            out.push_back(std::move(q));out.push_back(std::move(gate));continue;
        }
        if(r.layout=="split_index_queries_then_key"){
            if(!ends(name,".index_qk")||r.shape.size()!=2||r.shape[0]!=1LL*(iheads+1)*id)
                throw std::runtime_error("invalid index Q/K shape");
            const size_t k=times(id,static_cast<size_t>(r.shape[1])),q=times(iheads,k);
            const auto prefix=name.substr(0,name.size()-9);
            out.push_back({prefix+".iq",{{name,0,q}}});
            out.push_back({prefix+".ik",{{name,q,k}}});continue;
        }
        StageRequest request{name,{{name,0,n}}};
        if(r.layout=="widen_fp32")request.transform=BindingTransform::widen_fp32;
        if(r.layout=="widen_then_negative_exp")request.transform=BindingTransform::negative_exp_fp32;
        if(ends(name,".down")){
            const auto inject=name.substr(0,name.size()-5)+".inject";
            if(b.roles().count(inject)){
                if(!chosen.count(inject))throw std::runtime_error("missing selected HC injection role");
                const auto& ir=b.role(inject);
                if(ir.layout!="append_rows_to_down"||r.shape.size()!=2||ir.shape.size()!=2||r.shape[1]!=ir.shape[1])
                    throw std::runtime_error("incompatible HC injection shape");
                request.spans.push_back({inject,0,ir.bytes/2});
            }
        }
        out.push_back(std::move(request));
    }
    return out;
}
StagedBindings::StagedBindings(DeviceBackend& backend,int device,size_t budget,
                               const RuntimeBindings& bindings,const std::vector<StageRequest>& requests)
    :backend_(backend),device_(device){
    if(device<0||requests.empty())throw std::invalid_argument("invalid staging request");
    std::set<std::string> names;
    std::vector<size_t> sizes;
    size_t total=0;
    for(const auto& req:requests){
        if(req.output.empty()||!names.insert(req.output).second||req.spans.empty()||
           (req.transform!=BindingTransform::copy_bf16&&req.transform!=BindingTransform::widen_fp32&&
            req.transform!=BindingTransform::negative_exp_fp32))
            throw std::runtime_error("invalid stage output");
        size_t n=0;
        for(const auto& span:req.spans){
            const auto& role=bindings.role(span.role);
            const size_t elements=role.bytes/2;
            if(!span.count||span.offset>elements||span.count>elements-span.offset)
                throw std::runtime_error("staging span out of bounds");
            const auto expected=role.layout=="widen_fp32"?BindingTransform::widen_fp32:
                role.layout=="widen_then_negative_exp"?BindingTransform::negative_exp_fp32:BindingTransform::copy_bf16;
            if(req.transform!=expected)throw std::runtime_error("staging transform inconsistent with manifest");
            n=plus(n,span.count);
        }
        const size_t size=times(n,req.transform==BindingTransform::copy_bf16?2:4);
        total=plus(total,size);sizes.push_back(size);
    }
    if(total>budget)throw std::runtime_error("stage weight budget exceeded");
    allocations_.reserve(requests.size());
    try{
        for(size_t i=0;i<requests.size();++i){
            const auto& req=requests[i];
            void* p=backend_.allocate(device_,sizes[i]);
            if(!p)throw std::runtime_error("stage allocation returned null");
            allocations_.push_back(p);
            size_t offset=0;
            for(const auto& span:req.spans){
                const auto& role=bindings.role(span.role);
                const auto& tensor=bindings.source().bf16(role.tensor,role.shape);
                const char* src=tensor.data+span.offset*2;
                auto* dst=static_cast<unsigned char*>(p)+offset;
                if(req.transform==BindingTransform::copy_bf16){
                    backend_.upload(device_,dst,src,span.count*2);
                    offset+=span.count*2;
                }else{
                    std::vector<float> transformed(span.count);
                    for(size_t j=0;j<span.count;++j){
                        uint16_t raw;std::memcpy(&raw,src+2*j,2);
                        float value=bf16_to_float(raw);
                        if(req.transform==BindingTransform::negative_exp_fp32)value=-std::exp(value);
                        if(!std::isfinite(value))throw std::runtime_error("nonfinite derived parameter");
                        transformed[j]=value;
                    }
                    backend_.upload(device_,dst,transformed.data(),span.count*4);
                    offset+=span.count*4;
                }
            }
            outputs_.emplace(req.output,DeviceView{p,sizes[i],device_});
        }
        used_=total;
    }catch(...){release();throw;}
}
StagedBindings::~StagedBindings(){release();}
void StagedBindings::release() noexcept{
    for(auto i=allocations_.rbegin();i!=allocations_.rend();++i)backend_.release(device_,*i);
    allocations_.clear();
}
DeviceView StagedBindings::view(const std::string& name) const{
    const auto it=outputs_.find(name);
    if(it==outputs_.end())throw std::runtime_error("unknown staged output: "+name);
    return it->second;
}
}
