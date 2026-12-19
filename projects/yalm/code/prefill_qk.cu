#include "prefill.h"
#include <cuda_fp16.h>
#include <stdexcept>

void check_prefill_qk(float* out, const float* q, const f16_t* k, const PrefillQKShape& s) {
  if (!out || !q || !k || s.rows < 1 || s.rows > 64 || s.capacity < 1 || s.capacity > 4096 ||
      s.start_pos < 0 || s.rows > s.capacity || s.start_pos > s.capacity - s.rows ||
      s.kv_heads < 1 || s.heads < 1 || s.heads % s.kv_heads || s.heads / s.kv_heads > 8 ||
      s.head_dim < 1 || s.head_dim > 128)
    throw std::invalid_argument("Unsupported bounded prefill QK shape/pointers");
}

namespace {
void checked(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Control: same thread mapping/arithmetic as original attn_dot, but one launch
// includes all query rows. This separates launch batching from shared K reuse.
__global__ void qk_launch_batched(float* out, const float* q, const half* k, PrefillQKShape s) {
  const int row = blockIdx.z;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = blockIdx.y * blockDim.y + threadIdx.y;
  if (t > s.start_pos + row || h >= s.heads) return;
  const float* query = q + (size_t(row) * s.heads + h) * s.head_dim;
  const half* key = k + (size_t(t) * s.kv_heads + blockIdx.y) * s.head_dim;
  float score = 0;
  for (int i = 0; i < s.head_dim; ++i) score += query[i] * __half2float(key[i]);
  out[(size_t(row) * s.heads + h) * s.capacity + t] = score / sqrtf(float(s.head_dim));
}

__global__ void compare_qk(const float* actual, const float* reference, PrefillQKShape s, unsigned int* mismatches) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(s.rows) * s.heads * s.capacity) return;
  const int row = i / (size_t(s.heads) * s.capacity), t = i % s.capacity;
  if (t <= s.start_pos + row && __float_as_uint(actual[i]) != __float_as_uint(reference[i])) atomicAdd(mismatches, 1U);
}

// Each CTA loads 32 cached keys with contiguous channel loads, then reuses them
// for four query positions and all heads in one GQA group. Transposed, padded
// shared K makes both the load transpose and per-time-lane reads bank friendly.
// Each output still sums channels in order 0..head_dim-1, with no warp reduction.
template <int QueryRows>
__global__ void qk_shared_keys(float* out, const float* q, const half* k, PrefillQKShape s) {
  constexpr int Keys = 32;
  extern __shared__ float sm[];
  float* keys = sm;
  float* queries = keys + (Keys + 1) * s.head_dim;
  const int group = blockIdx.y, group_heads = s.heads / s.kv_heads;
  const int tid = threadIdx.y * 32 + threadIdx.x, threads = blockDim.x * blockDim.y;
  const int first_row = blockIdx.z * QueryRows, first_key = blockIdx.x * Keys;
  for (int flat = tid; flat < Keys * s.head_dim; flat += threads) {
    const int t = flat / s.head_dim, d = flat % s.head_dim;
    keys[d * (Keys + 1) + t] = first_key + t < s.start_pos + s.rows ?
      __half2float(k[(size_t(first_key + t) * s.kv_heads + group) * s.head_dim + d]) : 0.f;
  }
  for (int flat = tid; flat < QueryRows * group_heads * s.head_dim; flat += threads) {
    const int r = flat / (group_heads * s.head_dim);
    const int h = flat / s.head_dim % group_heads, d = flat % s.head_dim;
    queries[flat] = first_row + r < s.rows ?
      q[(size_t(first_row + r) * s.heads + group * group_heads + h) * s.head_dim + d] : 0.f;
  }
  __syncthreads();
  const int t = first_key + threadIdx.x, h = group * group_heads + threadIdx.y;
  float sums[QueryRows] = {};
  for (int d = 0; d < s.head_dim; ++d) {
    const float key = keys[d * (Keys + 1) + threadIdx.x];
#pragma unroll
    for (int r = 0; r < QueryRows; ++r)
      sums[r] += queries[(r * group_heads + threadIdx.y) * s.head_dim + d] * key;
  }
#pragma unroll
  for (int r = 0; r < QueryRows; ++r)
    if (first_row + r < s.rows && t <= s.start_pos + first_row + r)
      out[(size_t(first_row + r) * s.heads + h) * s.capacity + t] = sums[r] / sqrtf(float(s.head_dim));
}
}

void prefill_qk_batched_cuda(float* out, const float* q, const f16_t* k,
                            const PrefillQKShape& s, cudaStream_t stream) {
  check_prefill_qk(out, q, k, s);
  qk_launch_batched<<<dim3((s.start_pos + s.rows + 31) / 32, s.kv_heads, s.rows),
    dim3(32, s.heads / s.kv_heads), 0, stream>>>(out, q, reinterpret_cast<const half*>(k), s);
  checked(cudaGetLastError());
}

void prefill_qk_tiled_cuda(float* out, const float* q, const f16_t* k,
                          const PrefillQKShape& s, cudaStream_t stream) {
  check_prefill_qk(out, q, k, s);
  constexpr int rows = 4;
  const size_t shared = size_t(33 + rows * (s.heads / s.kv_heads)) * s.head_dim * sizeof(float);
  qk_shared_keys<rows><<<dim3((s.start_pos + s.rows + 31) / 32, s.kv_heads, (s.rows + rows - 1) / rows),
    dim3(32, s.heads / s.kv_heads), shared, stream>>>(out, q, reinterpret_cast<const half*>(k), s);
  checked(cudaGetLastError());
}

unsigned int prefill_qk_mismatches_cuda(const float* actual, const float* q, const f16_t* k,
                                      const PrefillQKShape& s, cudaStream_t stream) {
  // Deliberately slow, opt-in diagnostic. Allocations and synchronization here
  // are never part of normal inference or performance measurement.
  const size_t size = size_t(s.rows) * s.heads * s.capacity;
  float* reference = nullptr; unsigned int* counter = nullptr;
  checked(cudaMalloc(&reference, size * sizeof(float)));
  try {
    checked(cudaMalloc(&counter, sizeof(unsigned int)));
    checked(cudaMemsetAsync(counter, 0, sizeof(unsigned int), stream));
    prefill_qk_reference_cuda(reference, q, k, s, stream);
    compare_qk<<<(size+255)/256,256,0,stream>>>(actual,reference,s,counter);
    checked(cudaGetLastError());
    unsigned int changed = 0;
    checked(cudaMemcpyAsync(&changed,counter,sizeof(changed),cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    cudaFree(counter);cudaFree(reference);return changed;
  } catch (...) {cudaFree(counter);cudaFree(reference);throw;}
}
