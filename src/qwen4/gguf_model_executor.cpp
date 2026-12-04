#include "gguf_model_executor.h"
#include "gguf_stage_executor.h"
#include "pipeline_sequence.h"
#include <cuda_runtime.h>
#include <set>
#include <iostream>
namespace qwen4 {
namespace {
void check(cudaError_t e,const char* op){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
}
struct GgufModelExecutor::Impl {
    GgufWeights source;
    GgufConfig config;
    PipelineSequence sequence;
    std::vector<GgufDeviceReport> reports;
    std::vector<std::unique_ptr<GgufStageExecutor>> stages;
    Impl(const std::filesystem::path& directory,const std::vector<int>& devices,int context,size_t reserve)
        :source(directory),config(validate_qwen4_gguf(source)),sequence(context,config.eos){
        if(devices.empty()||devices.size()>4||std::set<int>(devices.begin(),devices.end()).size()!=devices.size())
            throw std::invalid_argument("provide one to four distinct CUDA device IDs");
        int count=0;check(cudaGetDeviceCount(&count),"visible CUDA devices");
        std::vector<size_t> capacities,totals;
        for(int gpu:devices){
            if(gpu<0||gpu>=count)throw std::invalid_argument("CUDA device unavailable");
            check(cudaSetDevice(gpu),"pipeline device");
            size_t free=0,total=0;check(cudaMemGetInfo(&free,&total),"pipeline memory");
            capacities.push_back(free);totals.push_back(total);
        }
        const auto plan=plan_qwen4_gguf(qwen4_gguf_specs(),capacities,reserve,context,false);
        for(size_t i=0;i<plan.size();++i){
            const auto& p=plan[i];
            if(p.total()>capacities[i])
                throw std::runtime_error("pipeline cannot fit requested context and reserve on GPU "+std::to_string(devices[i]));
        }
        constexpr double GiB=1073741824.0;
        for(size_t i=0;i<plan.size();++i){
            const auto& p=plan[i];
            std::cerr<<"GPU "<<devices[i]<<" layers "<<p.first<<"-"<<p.last-1
                     <<" plan "<<p.total()/GiB<<" / "<<capacities[i]/GiB<<" GiB free\n";
        }
        for(size_t i=0;i<plan.size();++i){
            auto stage=std::make_unique<GgufStageExecutor>(source,config,plan[i],devices[i],context,capacities[i]);
            reports.push_back({devices[i],capacities[i],totals[i],stage->allocated_bytes(),plan[i]});
            stages.push_back(std::move(stage));
        }
    }
    std::vector<float> forward(int token){
        return run_pipeline_token(sequence,token,static_cast<int>(stages.size()),
            [&](int stage,int tok,int pos,uint64_t prev,uint64_t older,const std::vector<float>& values){
                return stages[stage]->forward(tok,pos,prev,older,values);
            });
    }
};
GgufModelExecutor::GgufModelExecutor(const std::filesystem::path& dir,const std::vector<int>& devices,
                                     int context,size_t reserve)
    :impl_(std::make_unique<Impl>(dir,devices,context,reserve)){}
GgufModelExecutor::~GgufModelExecutor()=default;
std::vector<float> GgufModelExecutor::forward(int token){return impl_->forward(token);}
const std::vector<GgufDeviceReport>& GgufModelExecutor::reports()const{return impl_->reports;}
int GgufModelExecutor::position()const{return impl_->sequence.progress.next_position;}
}
