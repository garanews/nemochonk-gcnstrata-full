// Optional adapter DSO. No HIP resources are retained across encode calls.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>

namespace {
#define HIP(x) do { if ((x)!=hipSuccess) throw __LINE__; } while(0)
#define BLAS(x) do { if ((x)!=rocblas_status_success) throw __LINE__; } while(0)
constexpr int D=2048, F=6144, chunk=128;
__global__ void expand(const uint16_t* src,float* dst,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<n) dst[i]=__uint_as_float(unsigned(src[i])<<16);
}
template<bool Max> __device__ float reduce(float x,float* buf) {
    int i=threadIdx.x;
    buf[i]=x; __syncthreads();
    for (int j=128;j;j/=2) {
        if (i<j) buf[i]=Max?fmaxf(buf[i],buf[i+j]):buf[i]+buf[i+j];
        __syncthreads();
    }
    float r=buf[0]; __syncthreads(); return r;
}
__global__ void rms(const float* x,const float* gain,float* out) {
    __shared__ float buf[256];
    int b=blockIdx.x*D;
    float s=0;
    for (int i=threadIdx.x;i<D;i+=256) s+=x[b+i]*x[b+i];
    float a=rsqrtf(reduce<false>(s,buf)/D+1e-5f);
    for (int i=threadIdx.x;i<D;i+=256) out[b+i]=x[b+i]*a*gain[i];
}
__global__ void rope(float2* q,float2* k,int w) {
    int i=blockIdx.x*256+threadIdx.x, p=i/(D/2), f=i%64;
    float a=(f<32?p/w:p%w)*powf(10000.f,-float(2*(f%32)+f/32)/64.f);
    float c=cosf(a),s=sinf(a);
    float2 u=q[i],v=k[i];
    q[i]={u.x*c-u.y*s,u.x*s+u.y*c}; k[i]={v.x*c-v.y*s,v.x*s+v.y*c};
}
__global__ void softmax(float* a,int n) {
    __shared__ float buf[256];
    a+=blockIdx.x*n;
    float m=-INFINITY;
    for(int i=threadIdx.x;i<n;i+=256) m=fmaxf(m,a[i]);
    m=reduce<true>(m,buf);
    float s=0;
    for(int i=threadIdx.x;i<n;i+=256) s+=(a[i]=expf(a[i]-m));
    s=1.f/reduce<false>(s,buf);
    for(int i=threadIdx.x;i<n;i+=256) a[i]*=s;
}
__global__ void silu(float* g,const float* u) {
    int i=blockIdx.x*256+threadIdx.x;
    g[i]=g[i]*u[i]/(1.f+expf(-g[i]));
}
struct Work {
    float* pool=nullptr;
    uint16_t *host[2]{},*dev[2]{};
    hipStream_t transfer{},s{};
    hipEvent_t ready[2]{},used[2]{};
    rocblas_handle handle{};
    ~Work() {
        if(s) hipStreamSynchronize(s);
        if(transfer) hipStreamSynchronize(transfer);
        if(handle) rocblas_destroy_handle(handle);
        for(int j=0;j<2;j++) {
            if(ready[j]) hipEventDestroy(ready[j]);
            if(used[j]) hipEventDestroy(used[j]);
            if(host[j]) hipHostFree(host[j]);
        }
        if(pool) hipFree(pool);
        if(s) hipStreamDestroy(s);
        if(transfer) hipStreamDestroy(transfer);
    }
};
}

// x is the post-convolution, pre-normalized tower input. Weights ordered
// per layer: attention norm, Q/K/V/O, FFN norm, gate, up, down.
extern "C" int pixtral(float* x,int n,int w,const uint16_t** weights,int (*cancel)(),size_t* mem) {
    if(n<1 || n>12100 || w<1 || w>110 || n%w) return -1;
    try {
        HIP(hipSetDevice(3));
        size_t total;
        HIP(hipMemGetInfo(mem,&total));
        {
            Work a;
            HIP(hipStreamCreateWithFlags(&a.s,hipStreamNonBlocking));
            HIP(hipStreamCreateWithFlags(&a.transfer,hipStreamNonBlocking));
            BLAS(rocblas_create_handle(&a.handle));
            BLAS(rocblas_set_stream(a.handle,a.s));
            const int rows=n*D, maxw=D*F;
            size_t bytes=sizeof(float)*(size_t(rows)*12+2*maxw+16*chunk*n);
            HIP(hipMemGetInfo(mem+1,&total));
            if(mem[1]<bytes+(256ul<<20)) return -2;
            HIP(hipMalloc(&a.pool,bytes));
            float *r=a.pool,*t=r+rows,*q=t+rows,*k=q+rows,*v=k+rows,*o=v+rows;
            float *g=o+rows,*u=g+3*rows,*scores=u+3*rows,*matrix=scores+16*chunk*n;
            for(int j=0;j<2;++j) {
                a.dev[j]=reinterpret_cast<uint16_t*>(matrix+maxw)+j*maxw;
                HIP(hipHostMalloc(&a.host[j],maxw*2));
                HIP(hipEventCreateWithFlags(&a.ready[j],hipEventDisableTiming));
                HIP(hipEventCreateWithFlags(&a.used[j],hipEventDisableTiming));
            }
            HIP(hipMemcpyAsync(r,x,rows*4,hipMemcpyHostToDevice,a.s));
            int idx=0;
            auto load=[&](int count) {
                int j=idx%2;
                if(idx>=2) HIP(hipEventSynchronize(a.ready[j]));
                std::copy_n(weights[idx],count,a.host[j]);
                if(idx>=2) HIP(hipStreamWaitEvent(a.transfer,a.used[j],0));
                HIP(hipMemcpyAsync(a.dev[j],a.host[j],count*2,hipMemcpyHostToDevice,a.transfer));
                HIP(hipEventRecord(a.ready[j],a.transfer));
                HIP(hipStreamWaitEvent(a.s,a.ready[j],0));
                expand<<<(count+255)/256,256,0,a.s>>>(a.dev[j],matrix,count);
                HIP(hipEventRecord(a.used[j],a.s));
                ++idx;
            };
            const float one=1,zero=0,scale=1.f/sqrtf(128.f);
            constexpr auto T=rocblas_operation_transpose,N=rocblas_operation_none;
            auto linear=[&](float* in,float* out,int di,int dO,bool add=false) {
                load(di*dO);
                BLAS(rocblas_sgemm(a.handle,T,N,dO,n,di,&one,matrix,di,in,di,add?&one:&zero,out,dO));
            };
            for(int layer=0;layer<30;++layer) {
                if(cancel()) return -3;
                load(D); rms<<<n,256,0,a.s>>>(r,matrix,t);
                linear(t,q,D,D); linear(t,k,D,D); linear(t,v,D,D);
                rope<<<rows/512,256,0,a.s>>>((float2*)q,(float2*)k,w);
                for(int i=0;i<n;i+=chunk) {
                    int b=std::min(n-i,chunk);
                    BLAS(rocblas_sgemm_strided_batched(a.handle,T,N,n,b,128,&scale,k,D,128,
                         q+i*D,D,128,&zero,scores,n,b*n,16));
                    softmax<<<16*b,256,0,a.s>>>(scores,n);
                    BLAS(rocblas_sgemm_strided_batched(a.handle,N,N,128,b,n,&one,v,D,128,
                         scores,n,n*b,&zero,o+i*D,D,128,16));
                }
                linear(o,r,D,D,true);
                load(D); rms<<<n,256,0,a.s>>>(r,matrix,t);
                linear(t,g,D,F); linear(t,u,D,F);
                silu<<<n*F/256,256,0,a.s>>>(g,u);
                linear(g,r,F,D,true);
                HIP(hipGetLastError());
            }
            HIP(hipMemcpyAsync(x,r,rows*4,hipMemcpyDeviceToHost,a.s));
            HIP(hipStreamSynchronize(a.s));
            HIP(hipMemGetInfo(mem+2,&total));
        }
        HIP(hipMemGetInfo(mem+3,&total));
        return 0;
    } catch(int line) { return line; }
}
