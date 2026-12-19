#include "decode_attention.h"
#include "model.h"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdexcept>

namespace {
void validate(const DecodeAttentionShape& s, int splits) {
  if (s.length < 1 || s.length > s.capacity || s.capacity > 4096 ||
      s.heads < 1 || s.kv_heads < 1 || s.heads % s.kv_heads ||
      s.heads / s.kv_heads > 8 || s.head_dim < 1 || s.head_dim > 128 ||
      (splits != 1 && splits != 2 && splits != 4 && splits != 8 && splits != 16))
    throw std::invalid_argument("Unsupported experimental decode attention shape/splits");
}
__device__ float warp_max(float x) {
  for (int n=16;n;n/=2) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,n));
  return x;
}
__device__ float warp_sum(float x) {
  for (int n=16;n;n/=2) x+=__shfl_xor_sync(0xffffffff,x,n);
  return x;
}

// One warp per Q head, sharing staged K/V with the other heads in its GQA group.
// Keep the unnormalized numerator, maximum and sum separately. Combining via
// rounded FP32 log-sum-exp loses low bits when a large maximum is added to log(l).
__global__ void decode_attention_tiles(float* out, const float* q, const half* k,
                                     const half* v, float* partial,
                                     DecodeAttentionShape s, int splits) {
  extern __shared__ float storage[];
  const int d=s.head_dim, group=s.heads/s.kv_heads;
  float* sq=storage;
  half* sk=reinterpret_cast<half*>(sq+group*d);
  half* sv=sk+d*33;
  const int lane=threadIdx.x%32, warp=threadIdx.x/32;
  const int h=blockIdx.x*group+warp, split=blockIdx.y;
  const int span=(s.length+splits-1)/splits;
  const int begin=split*span, end=min(begin+span,s.length);
  for(int i=threadIdx.x;i<group*d;i+=blockDim.x) sq[i]=q[blockIdx.x*group*d+i];
  float m=-CUDART_INF_F, l=0, acc[4]={0,0,0,0};
  for(int start=begin;start<end;start+=32) {
    const int count=min(32,end-start);
    for(int i=threadIdx.x;i<32*d;i+=blockDim.x) {
      const int t=i/d, c=i%d;
      half key=__float2half(0),value=__float2half(0);
      if(t<count) {
        const size_t index=(size_t(start+t)*s.kv_heads+blockIdx.x)*d+c;
        key=k[index];value=v[index];
      }
      sk[c*33+t]=key;sv[c*33+t]=value;
    }
    __syncthreads();
    float score=0;
    for(int c=0;c<d;++c) score=fmaf(sq[warp*d+c],__half2float(sk[c*33+lane]),score);
    score=lane<count?score/sqrtf(float(d)):-CUDART_INF_F;
    const float next_m=fmaxf(m,warp_max(score));
    const float alpha=expf(m-next_m);
    const float p=lane<count?expf(score-next_m):0;
    l=l*alpha+warp_sum(p);m=next_m;
    #pragma unroll
    for(int j=0;j<4;++j) acc[j]*=alpha;
    for(int t=0;t<count;++t) {
      const float prob=__shfl_sync(0xffffffff,p,t);
      #pragma unroll
      for(int j=0;j<4;++j) if(lane+32*j<d)
        acc[j]=fmaf(prob,__half2float(sv[(lane+32*j)*33+t]),acc[j]);
    }
    __syncthreads();
  }
  const size_t base=(size_t(split)*s.heads+h)*(d+2);
  #pragma unroll
  for(int j=0;j<4;++j) if(lane+32*j<d) {
    const float value=l>0?acc[j]/l:0;
    if(splits==1) out[h*d+lane+32*j]=value;
    else partial[base+lane+32*j]=acc[j];
  }
  if(splits>1 && lane==0) { partial[base+d]=m;partial[base+d+1]=l; }
}
__global__ void decode_attention_merge(float* out, const float* partial,
                                     DecodeAttentionShape s, int splits) {
  __shared__ float weights[16];
  const int h=blockIdx.x, i=threadIdx.x, d=s.head_dim;
  if(i<32) {
    const size_t base=(size_t(i)*s.heads+h)*(d+2);
    const float m=i<splits?partial[base+d]:-CUDART_INF_F;
    const float l=i<splits?partial[base+d+1]:0;
    const float maximum=warp_max(m);
    const float weight=i<splits?expf(m-maximum):0;
    const float sum=warp_sum(weight*l);
    if(i<splits) weights[i]=weight/sum;
  }
  __syncthreads();
  if(i<d) {
    float sum=0;
    for(int n=0;n<splits;++n) sum=fmaf(weights[n],partial[(size_t(n)*s.heads+h)*(d+2)+i],sum);
    out[h*d+i]=sum;
  }
}
} // namespace

size_t decode_attention_workspace_floats(const DecodeAttentionShape& s, int splits) {
  validate(s,splits);
  return splits==1?0:size_t(splits)*s.heads*(s.head_dim+2);
}
void decode_attention_cuda(float* out,const float* q,const f16_t* k,const f16_t* v,
                           float* workspace,const DecodeAttentionShape& s,int splits,
                           cudaStream_t stream) {
  validate(s,splits);
  if(!out||!q||!k||!v||(splits>1&&!workspace)) throw std::invalid_argument("Null decode attention buffer");
  const int group=s.heads/s.kv_heads;
  const size_t shared=group*s.head_dim*sizeof(float)+2*s.head_dim*33*sizeof(half);
  decode_attention_tiles<<<dim3(s.kv_heads,splits),32*group,shared,stream>>>(
    out,q,reinterpret_cast<const half*>(k),reinterpret_cast<const half*>(v),workspace,s,splits);
  if(splits>1) decode_attention_merge<<<s.heads,128,0,stream>>>(out,workspace,s,splits);
  const auto error=cudaGetLastError();
  if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void decode_attention_graph_cuda(CudaGraph& graph,const std::string& key,float* out,
                                 const float* q,const f16_t* k,const f16_t* v,
                                 float* workspace,const DecodeAttentionShape& shape,int splits,
                                 cudaStream_t stream) {
  validate(shape,splits);
  DecodeAttentionShape s=shape;
  cudaKernelNodeParams params{};
  params.func=reinterpret_cast<void*>(decode_attention_tiles);
  params.gridDim=dim3(s.kv_heads,splits);
  params.blockDim=dim3(32*(s.heads/s.kv_heads));
  params.sharedMemBytes=(s.heads/s.kv_heads)*s.head_dim*sizeof(float)+2*s.head_dim*33*sizeof(half);
  void* args[]={&out,&q,&k,&v,&workspace,&s,&splits};params.kernelParams=args;
  graph.add_or_update_kernel_node(key+":tiles",params,stream);
  if(splits>1) {
    params.func=reinterpret_cast<void*>(decode_attention_merge);
    params.gridDim=dim3(s.heads);params.blockDim=dim3(128);params.sharedMemBytes=0;
    void* merge_args[]={&out,&workspace,&s,&splits};params.kernelParams=merge_args;
    graph.add_or_update_kernel_node(key+":merge",params,stream);
  }
}
