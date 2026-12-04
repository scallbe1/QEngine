#include "../src/qwen4/delta_step.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

static void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
struct Buffer {
    float* data=nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(float))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void upload(const std::vector<float>& v) {
        check(cudaMemcpy(data,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice));
    }
    void compare(const std::vector<float>& expected) {
        std::vector<float> actual(expected.size());
        check(cudaMemcpy(actual.data(),data,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for (size_t i=0;i<actual.size();++i)
            if (!std::isfinite(actual[i]) || std::fabs(actual[i]-expected[i])>1e-5f+1e-5f*std::fabs(expected[i]))
                throw std::runtime_error("DeltaNet numerical mismatch");
    }
};
static void run(qwen4::DeltaShape s) {
    const size_t nk=static_cast<size_t>(s.key_heads)*s.key_dim;
    const size_t nv=static_cast<size_t>(s.value_heads)*s.value_dim;
    const size_t ns=nv*s.key_dim;
    std::vector<float> q(nk),k(nk),v(nv),d(s.value_heads),b(s.value_heads),state(ns),out(nv);
    Buffer dq(nk),dk(nk),dv(nv),dd(d.size()),db(b.size()),ds(ns),dy(nv);
    ds.upload(state);
    for(int t=0;t<8;++t) {
        for(size_t i=0;i<nk;++i) {
            q[i]=(static_cast<int>((i+t)%7)-3)*0.0125f;
            k[i]=(static_cast<int>((i*3+t)%11)-5)*0.0125f;
        }
        for(size_t i=0;i<nv;++i) v[i]=(static_cast<int>((i+t*3)%13)-6)*0.125f;
        for(size_t i=0;i<d.size();++i) {
            d[i]=0.5f+0.125f*(i%4); b[i]=0.25f*(i%5);
        }
        dq.upload(q);dk.upload(k);dv.upload(v);dd.upload(d);db.upload(b);
        qwen4::delta_step_reference(s,q.data(),k.data(),v.data(),d.data(),b.data(),state.data(),out.data());
        qwen4::delta_step(s,dq.data,dk.data,dv.data,dd.data,db.data,ds.data,dy.data,nullptr);
        check(cudaDeviceSynchronize());
        ds.compare(state);dy.compare(out);
    }
}
int main() {
    int count=0;
    if(cudaGetDeviceCount(&count)!=cudaSuccess||count==0) return 77;
    for(int i=0;i<count;++i) {
        check(cudaSetDevice(i));
        run({1,2,7,13});run({16,32,128,128});
        std::printf("GPU %d: DeltaNet recurrent smoke passed\n",i);
    }
}
