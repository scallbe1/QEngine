#include "gguf_stage_executor.h"
#include "gguf_layer_bindings.h"
#include "stage_memory.h"
#include "cuda_backend.h"
#include "activation_trace_cuda.h"
#include <cuda_runtime.h>
#include <limits>
namespace qwen4 {
namespace {
void check(cudaError_t e,const char* op){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
class Arena {
public:
    Arena(CudaBackend& backend,int device,size_t budget):backend_(backend),device_(device),budget_(budget){}
    ~Arena(){for(auto p:alloc_)backend_.release(device_,p);}
    Arena(const Arena&)=delete;Arena& operator=(const Arena&)=delete;
    template<class T>T* get(size_t n,bool zero=false){
        if(!n)return nullptr;
        if(n>(budget_-used_)/sizeof(T))throw std::runtime_error("stage state/scratch budget exceeded");
        const size_t bytes=n*sizeof(T);
        void* p=backend_.allocate(device_,bytes);
        try{alloc_.push_back(p);}catch(...){backend_.release(device_,p);throw;}
        used_+=bytes;
        if(zero)check(cudaMemset(p,0,bytes),"zero stage state");
        return static_cast<T*>(p);
    }
    size_t used()const{return used_;}
private:
    CudaBackend& backend_;int device_;size_t budget_,used_=0;
    std::vector<void*> alloc_;
};
}
struct GgufStageExecutor::Impl {
    struct Layer {
        int id=0;
        BlockWeights block{};
        DeltaBlockMixer delta{};
        SparseBlockMixer sparse{};
        BlockProgress progress;
    };
    CudaBackend backend;
    StagePlan plan;
    GgufConfig config;
    int gpu,context;
    BlockProgress progress;
    std::unique_ptr<GgufStageWeights> weights;
    std::unique_ptr<Arena> arena;
    std::unique_ptr<KvCache> kv;
    std::unique_ptr<EngramTable> table;
    std::vector<Layer> layers;
    BlockScratch scratch{};
    DeltaForwardScratch delta_scratch{};
    SparseForwardScratch sparse_scratch{};
    EngramScratch engram_scratch{};
    uint16_t* engram_embedding=nullptr;
    float *residual=nullptr,*logits=nullptr,*engram_history=nullptr;
    EngramWeights engram_weights{};
    HcWeights output_hc{};
    const uint16_t *embedding=nullptr,*head=nullptr;

    Impl(const GgufWeights& source,const GgufConfig& cfg,StagePlan p,int device,int ctx,size_t capacity)
        :plan(p),config(cfg),gpu(device),context(ctx){
        if(p.mtp||p.first<0||p.last>40||p.first>=p.last||ctx<=0||ctx>1048576||device<0)
            throw std::invalid_argument("invalid or unsupported trunk stage");
        const auto specs=qwen4_gguf_specs();
        const auto names=stage_tensor_names(specs,p);
        const size_t scratch_bytes=stage_scratch_bytes(p,ctx);
        if(p.total()>capacity||scratch_bytes>p.reserve||p.weights>capacity||p.kv>capacity-p.weights)
            throw std::runtime_error("stage estimate exceeds device budget");
        check(cudaSetDevice(gpu),"stage device");
        weights=std::make_unique<GgufStageWeights>(backend,gpu,p.weights,source,specs,names);
        const int ns=stage_sparse_layers(p);
        if(ns){
            KvCacheSpec spec{ns,ctx,2,256,Kv16::fp16};
            if(spec.total_bytes()!=p.kv)throw std::runtime_error("stage KV accounting mismatch");
            kv=std::make_unique<KvCache>(backend,gpu,spec,p.kv);
        }else if(p.kv)throw std::runtime_error("unexpected stage KV reservation");
        arena=std::make_unique<Arena>(backend,gpu,p.state+p.index+scratch_bytes);
        auto f=[&](size_t n,bool zero=false){return arena->get<float>(n,zero);};
        auto b=[&](size_t n){return arena->get<uint16_t>(n);};
        residual=f(8192);
        scratch={{f(8192),f(260),f(256),f(8192)},f(2048),f(4),f(2048),f(257),f(512),f(2048)};
        if(stage_has_delta(p)){
            delta_scratch={f(8192),f(8192),f(32),f(32),f(4096),f(2048),f(2048),
                           f(32),f(32),f(4096),f(4096)};
        }
        if(ns){
            const size_t sel=stage_selection_elements(ctx);
            sparse_scratch={f(4096),f(512),f(512),f(4096),f(4096),f(512),f(512),f(128),f(512),
                            f(std::max(1,ctx/4)),f(4096),f(4096),f(sel),
                            b(512),b(512),arena->get<int>(sel),sel};
        }
        if(p.first==0)embedding=weights->bf16("token_embd.weight",0,size_t(248320)*2048);
        if(p.last==40){
            logits=f(248320);
            head=weights->bf16("output.weight",0,size_t(248320)*2048);
            output_hc=gguf_hc_weights(*weights,"output_hc_",false);
        }
        if(p.first<=1&&p.last>1){
            table=std::make_unique<EngramTable>(source.get("per_layer_token_embd.weight","BF16",{160003584,128}));
            engram_weights=gguf_engram_weights(*weights);
            engram_scratch={f(2048),f(8192),f(2048),f(8192),f(8192)};
            engram_embedding=b(2048);
            engram_history=f(9*8192,true);
        }
        int cache_layer=0;
        for(int i=p.first;i<p.last;++i){
            Layer l;
            l.id=i;l.block=gguf_block_weights(*weights,i);
            if(i%4==3){
                const size_t pool=size_t(ctx/4)*128;
                l.sparse={gguf_sparse_shape(),gguf_sparse_weights(*weights,i),sparse_scratch,
                          {b(4*128),b(pool),4*128,pool},kv.get(),cache_layer++};
            }else{
                l.delta={gguf_delta_shape(),gguf_delta_weights(*weights,i),delta_scratch,
                         f(3*8192,true),f(size_t(32)*128*128,true),1e-6f};
            }
            layers.push_back(std::move(l));
        }
        if(arena->used()!=p.state+p.index+scratch_bytes)
            throw std::runtime_error("stage state/scratch accounting mismatch");
        check(cudaDeviceSynchronize(),"stage initialization");
    }
    std::vector<float> run(int token,int position,uint64_t previous,uint64_t older,const std::vector<float>& input){
        progress.require(position);
        if(token<0||token>=248320||position>=context||previous>=248320||older>=248320||
           (plan.first==0?!input.empty():input.size()!=8192))
            throw std::invalid_argument("invalid stage token, context or input");
        check(cudaSetDevice(gpu),"stage forward device");
        progress.poisoned=true;
        if(plan.first==0)embed_token(gguf_token_shape(),embedding,token,residual,nullptr);
        else check(cudaMemcpy(residual,input.data(),8192*sizeof(float),cudaMemcpyHostToDevice),"stage residual input");
        const char* trace=position==0?trace_directory():nullptr;
        if(trace&&plan.first==0)trace_device_activation(trace,"hc_init",0,residual,8192,nullptr);
        for(auto& layer:layers){
            scratch.trace_layer=layer.id;
            BlockEngram engram{};
            const BlockEngram* hook=nullptr;
            if(layer.id==1){
                std::vector<EngramHashHead> heads;
                for(int i=0;i<16;++i)heads.push_back({config.offsets[i],config.head_sizes[i],i>=8});
                engram={table.get(),engram_rows(token,previous,older,config.eos,config.multipliers,heads,table->rows()),
                        gguf_engram_shape(),engram_weights,engram_scratch,engram_embedding,engram_history};
                hook=&engram;
            }
            if(layer.id%4==3)transformer_block(gguf_hc_shape(),layer.block,scratch,layer.sparse,
                        layer.progress,position,residual,nullptr,hook);
            else transformer_block(gguf_hc_shape(),layer.block,scratch,layer.delta,
                        layer.progress,position,residual,nullptr,hook);
        }
        const bool final=plan.last==40;
        if(final)token_logits(gguf_token_shape(),gguf_hc_shape(),output_hc,scratch.hc,residual,
                              scratch.mixed,head,0,248320,logits,nullptr);
        if(trace&&final)trace_device_activation(trace,"result_norm",0,scratch.mixed,2048,nullptr);
        std::vector<float> out(final?248320:8192);
        check(cudaMemcpy(out.data(),final?logits:residual,out.size()*sizeof(float),cudaMemcpyDeviceToHost),"stage output");
        check(cudaDeviceSynchronize(),"stage completion");
        for(float x:out)if(!std::isfinite(x))throw std::runtime_error("nonfinite stage output");
        ++progress.next_position;progress.poisoned=false;
        return out;
    }
    size_t bytes()const{return weights->used_bytes()+(kv?kv->allocated_bytes():0)+arena->used();}
};
GgufStageExecutor::GgufStageExecutor(const GgufWeights& source,const GgufConfig& config,StagePlan plan,
                                   int device,int context,size_t capacity)
    :impl_(std::make_unique<Impl>(source,config,plan,device,context,capacity)){}
GgufStageExecutor::~GgufStageExecutor()=default;
std::vector<float> GgufStageExecutor::forward(int token,int position,uint64_t previous,uint64_t older,
                                            const std::vector<float>& input){
    return impl_->run(token,position,previous,older,input);
}
size_t GgufStageExecutor::allocated_bytes()const{return impl_->bytes();}
int GgufStageExecutor::device()const{return impl_->gpu;}
}
