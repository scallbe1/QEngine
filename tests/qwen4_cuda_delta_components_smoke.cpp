#include "../src/qwen4/delta_components.h"
#include "../src/qwen4/delta_components_reference.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
static void check(cudaError_t s) {
    if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
template<typename T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) {check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){cudaFree(p);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void upload(const std::vector<T>& v){check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
};
static void compare(const Buffer<float>& b,const std::vector<float>& e) {
    std::vector<float> a(e.size());
    check(cudaMemcpy(a.data(),b.p,a.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<a.size();++i)
        if(!std::isfinite(a[i])||std::fabs(a[i]-e[i])>1e-4f+1e-4f*std::fabs(e[i]))
            throw std::runtime_error("DeltaNet component mismatch");
}
static void run(int rows,int cols,int heads,int dim) {
    using namespace qwen4;
    const int ch=rows;
    const size_t n=static_cast<size_t>(heads)*dim;
    std::vector<uint16_t> w(static_cast<size_t>(rows)*cols),cw(4*ch);
    const uint16_t p[]={0x3d80,0xbd80,0x3e00,0xbe00,0};
    for(size_t i=0;i<w.size();++i)w[i]=p[(i+i/13)%5];
    for(size_t i=0;i<cw.size();++i)cw[i]=p[i%5];
    std::vector<float> x(cols),proj(rows),hist(3*ch),conv(ch),q(n),k(n),qo(n),ko(n);
    std::vector<float> a(heads),b(heads),A(heads,-1.f),dt(heads,0.2f),decay(heads),beta(heads);
    Buffer<uint16_t> dw(w.size()),dcw(cw.size());dw.upload(w);dcw.upload(cw);
    Buffer<float> dx(cols),dp(rows),dh(hist.size()),dc(ch),dq(n),dk(n),dqo(n),dko(n);
    Buffer<float> da(heads),db(heads),dA(heads),ddt(heads),dd(heads),dB(heads);
    dh.upload(hist);dA.upload(A);ddt.upload(dt);
    for(int t=0;t<3;++t) {
        for(int i=0;i<cols;++i)x[i]=((i+t)%11-5)*0.0625f;
        dx.upload(x);
        delta_projection_reference(w.data(),x.data(),proj.data(),rows,cols);
        delta_projection(dw.p,dx.p,dp.p,rows,cols,nullptr);
        delta_conv_reference(cw.data(),proj.data(),hist.data(),conv.data(),ch);
        delta_conv(dcw.p,dp.p,dh.p,dc.p,ch,nullptr);
        compare(dp,proj);compare(dc,conv);compare(dh,hist);
        for(size_t i=0;i<n;++i){q[i]=(static_cast<int>(i%7)-3)*0.1f;k[i]=(static_cast<int>(i%11)-5)*0.1f;}
        dq.upload(q);dk.upload(k);
        delta_qk_reference(q.data(),k.data(),qo.data(),ko.data(),heads,dim,1e-6f);
        delta_qk(dq.p,dk.p,dqo.p,dko.p,heads,dim,1e-6f,nullptr);
        compare(dqo,qo);compare(dko,ko);
        for(int i=0;i<heads;++i){a[i]=i%3-1.f;b[i]=i%5-2.f;}
        da.upload(a);db.upload(b);
        delta_gates_reference(a.data(),b.data(),A.data(),dt.data(),decay.data(),beta.data(),heads);
        delta_gates(da.p,db.p,dA.p,ddt.p,dd.p,dB.p,heads,nullptr);
        compare(dd,decay);compare(dB,beta);
    }
}
int main(){
    int count=0;
    if(cudaGetDeviceCount(&count)!=cudaSuccess||count==0)return 77;
    for(int i=0;i<count;++i){
        check(cudaSetDevice(i));run(17,13,2,7);run(8192,2048,16,128);
        std::printf("GPU %d: DeltaNet components passed\n",i);
    }
}
