#include "quant_ffn.h"
#include <cstdint>
#include <stdexcept>

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<bool Reference>
__device__ float weight(const void* w, size_t index, float scale) {
  if constexpr (Reference) return static_cast<const float*>(w)[index];
  // Materialize the FP32 dequantized value before FMA, matching the reference.
  return __fmul_rn(float(static_cast<const int8_t*>(w)[index]), scale);
}
__device__ float reduce(float value) {
  for (int offset = 16; offset; offset /= 2)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}
template<bool Reference>
__device__ float dot(const void* w, const float* x, const float* scales,
                    int channel, int in, int lane) {
  float sum = 0;
  const float scale = Reference ? 1.f : scales[channel];
  for (int k = lane; k < in; k += 32)
    sum += weight<Reference>(w, size_t(channel) * in + k, scale) * x[k];
  return reduce(sum);
}
template<bool Reference>
__global__ void linear(float* y, const float* x, const void* w,
                      const float* scales, int rows, int in, int out) {
  const int lane = threadIdx.x & 31;
  const int channel = blockIdx.x * 4 + threadIdx.x / 32;
  const int first = blockIdx.y * 8;
  if (channel >= out) return; // Whole warp; this kernel has no CTA barrier.
  const float scale = Reference ? 1.f : scales[channel];
  float sums[8] = {};
  for (int k = lane; k < in; k += 32) {
    const float v = weight<Reference>(w, size_t(channel) * in + k, scale);
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (first + r < rows) sums[r] += v * x[size_t(first + r) * in + k];
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float sum = reduce(sums[r]);
    if (!lane && first + r < rows) y[size_t(first + r) * out + channel] = sum;
  }
}
template<bool Reference>
__global__ void swiglu(float* y, const float* x, const void* w1, const void* w3,
                      const float* s1, const float* s3, int in, int out) {
  const int channel = blockIdx.x, lane = threadIdx.x;
  if (channel >= out) return;
  const float a = dot<Reference>(w1, x, s1, channel, in, lane);
  const float b = dot<Reference>(w3, x, s3, channel, in, lane);
  if (!lane) y[channel] = (a / (1.f + expf(-a))) * b;
}
template<bool Reference>
__global__ void down(float* residual, const float* x, const void* w,
                    const float* scales, int in, int out) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const int channel = blockIdx.x * 32 + warp;
  // Inactive warps still reach the barrier on a partial output tile.
  const float sum = channel < out ? dot<Reference>(w, x, scales, channel, in, lane) : 0.f;
  __shared__ float values[32];
  if (!lane) values[warp] = sum;
  __syncthreads();
  if (threadIdx.x < 32 && blockIdx.x * 32 + lane < out)
    residual[blockIdx.x * 32 + lane] += values[lane];
}
void dimensions(float* y, const float* x, const void* w, const float* scales,
                int rows, int in, int out, bool reference) {
  if (!y || !x || !w || (!reference && !scales) || rows < 1 || in < 1 || out < 1)
    throw std::invalid_argument("Invalid experimental W8A32 linear arguments");
}
}
void ffn_w8a32_linear_cuda(float* y, const float* x, const void* w,
    const float* scales, int rows, int in, int out, bool reference, cudaStream_t stream) {
  dimensions(y, x, w, scales, rows, in, out, reference);
  const dim3 grid((out + 3) / 4, (rows + 7) / 8);
  if (reference) linear<true><<<grid, 128, 0, stream>>>(y, x, w, scales, rows, in, out);
  else linear<false><<<grid, 128, 0, stream>>>(y, x, w, scales, rows, in, out);
  check(cudaGetLastError());
}
void ffn_w8a32_swiglu_cuda(float* y, const float* x, const void* w1,
    const void* w3, const float* s1, const float* s3, int in, int out,
    bool reference, cudaStream_t stream) {
  dimensions(y, x, w1, s1, 1, in, out, reference);
  if (!w3 || (!reference && !s3)) throw std::invalid_argument("Missing W8A32 up weights");
  if (reference) swiglu<true><<<out, 32, 0, stream>>>(y, x, w1, w3, s1, s3, in, out);
  else swiglu<false><<<out, 32, 0, stream>>>(y, x, w1, w3, s1, s3, in, out);
  check(cudaGetLastError());
}
void ffn_w8a32_down_cuda(float* residual, const float* x, const void* w,
    const float* scales, int in, int out, bool reference, cudaStream_t stream) {
  dimensions(residual, x, w, scales, 1, in, out, reference);
  if (reference) down<true><<<(out + 31) / 32, 1024, 0, stream>>>(residual, x, w, scales, in, out);
  else down<false><<<(out + 31) / 32, 1024, 0, stream>>>(residual, x, w, scales, in, out);
  check(cudaGetLastError());
}
