#include "prefill.h"
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>

// Ported from the direct-WX experiment (5a436d2). Consume adjacent pairs in
// their loading lane; only the final reduction shuffles remain. Unlike the
// scalar projection, each lane sums k=2*lane,2*lane+1,2*lane+64,... .
template <bool PackedW, bool PackedX>
__global__ void linear_w16a32_direct_vector(float* y,const float* x,const half* w,
                                            int rows,int in,int out) {
  const int lane=threadIdx.x&31,channel=blockIdx.x*4+threadIdx.x/32,first_row=blockIdx.y*8;
  if(channel>=out)return; // Uniform within each warp; there are no CTA barriers.
  float sums[8]={};
  for(int base=0;base<in;base+=64) {
    const int k=base+2*lane;
    float w0,w1;
    if constexpr(PackedW) {
      const unsigned bits=*reinterpret_cast<const unsigned*>(w+size_t(channel)*in+k);
      const float2 pair=__half22float2(__halves2half2(
        __ushort_as_half((unsigned short)bits),__ushort_as_half((unsigned short)(bits>>16))));
      w0=pair.x;w1=pair.y;
    } else {
      w0=__half2float(w[size_t(channel)*in+k]);
      w1=__half2float(w[size_t(channel)*in+k+1]);
    }
#pragma unroll
    for(int r=0;r<8;++r)if(first_row+r<rows) {
      const float* row=x+size_t(first_row+r)*in+k;
      float a0,a1;
      if constexpr(PackedX) {
        const float2 pair=*reinterpret_cast<const float2*>(row);
        a0=pair.x;a1=pair.y;
      } else {a0=row[0];a1=row[1];}
      sums[r]+=w0*a0;
      sums[r]+=w1*a1;
    }
  }
#pragma unroll
  for(int r=0;r<8;++r) {
    for(int offset=16;offset;offset/=2)sums[r]+=__shfl_down_sync(0xffffffff,sums[r],offset);
    if(lane==0&&first_row+r<rows)y[size_t(first_row+r)*out+channel]=sums[r];
  }
}

void prefill_linear_direct_vector_cuda(float* y,const float* x,const f16_t* w,
                                        int rows,int in,int out,int method,cudaStream_t stream) {
  if(!y||!x||!w||rows<1||rows>64||in<1||out<1||method<0||method>2)
    throw std::invalid_argument("Invalid direct-vector W16A32 input");
  // A complete 64-element tile and aligned row starts make both loads safe.
  // Unsupported shapes/pointers retain the original scalar arithmetic.
  if(in%64 || (reinterpret_cast<uintptr_t>(x)&7) || (reinterpret_cast<uintptr_t>(w)&3)) {
    prefill_linear_cuda(y,x,w,rows,in,out,stream);return;
  }
  const dim3 grid((out+3)/4,(rows+7)/8);
  if(method==0)linear_w16a32_direct_vector<false,false><<<grid,128,0,stream>>>(y,x,reinterpret_cast<const half*>(w),rows,in,out);
  else if(method==1)linear_w16a32_direct_vector<true,false><<<grid,128,0,stream>>>(y,x,reinterpret_cast<const half*>(w),rows,in,out);
  else linear_w16a32_direct_vector<true,true><<<grid,128,0,stream>>>(y,x,reinterpret_cast<const half*>(w),rows,in,out);
  const auto error=cudaGetLastError();if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));
}
