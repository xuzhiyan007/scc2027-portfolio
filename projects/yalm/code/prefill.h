#pragma once

#include "codec.h"
#include <cuda_runtime_api.h>
#include <memory>

struct Config;
enum class PrefillBackend { Serial, ChunkReference, ChunkF32, ChunkF32QK };
PrefillBackend parse_prefill_backend(const std::string& name);

// CUDA-only reusable storage, allocated before request timing. One block's
// activations are reused across layers; KV remains in the existing Model.
struct PrefillWorkspace {
  explicit PrefillWorkspace(std::shared_ptr<Config> config, int capacity, bool multi_query_qk = false);
  ~PrefillWorkspace();
  PrefillWorkspace(const PrefillWorkspace&) = delete;
  PrefillWorkspace& operator=(const PrefillWorkspace&) = delete;
  std::shared_ptr<Config> config;
  int capacity;
  size_t bytes;
  float *storage = nullptr, *x = nullptr, *norm = nullptr, *attention = nullptr;
  float *q = nullptr, *k = nullptr, *v = nullptr, *hidden = nullptr, *gate = nullptr;
  float* scores = nullptr; // Optional bounded [capacity,heads,context] FP32 QK scores.
  bool verify_qk = false; // Diagnostic only: original-QK shadow and exact score check.
  size_t qk_verified_scores = 0;
  int* tokens = nullptr;
};

void prefill_embedding_cuda(float* x, const f16_t* table, const int* ids,
                            int rows, int dim, cudaStream_t stream);

// Row-major Y[rows,out] = X[rows,in] * W[out,in]^T.
// W stays FP16; X, accumulation and Y stay FP32. No Tensor Core/A16 path.
void prefill_linear_cuda(float* y, const float* x, const f16_t* w,
                         int rows, int in, int out, cudaStream_t stream);

// Adopted Prefill FFN projection: each lane directly consumes adjacent pairs.
// FP16 weights / FP32 activation and accumulation; changes FP32 sum grouping.
// Methods 0/1 are diagnostic controls; inference selects 2 (packed W + float2 X).
// Unsupported dimensions or alignment fall back to prefill_linear_cuda.
void prefill_linear_direct_vector_cuda(float* y, const float* x, const f16_t* w,
                                      int rows, int in, int out, int method,
                                      cudaStream_t stream);

// Diagnostic/reference entry using the existing one-warp-per-output GEMV.
void prefill_linear_reference_cuda(float* y, const float* x, const f16_t* w,
                                   int rows, int in, int out, cudaStream_t stream);

// Experimental causal QK operator only. No default inference path selects it.
// Q [rows,heads,head_dim] FP32; existing K cache [capacity,kv_heads,head_dim] FP16;
// scores [rows,heads,capacity] FP32. Only t<=start_pos+row is written.
struct PrefillQKShape {
  int rows, start_pos, capacity, heads, kv_heads, head_dim;
};
using PrefillQK = void (*)(float*, const float*, const f16_t*, const PrefillQKShape&, cudaStream_t);
void check_prefill_qk(float*, const float*, const f16_t*, const PrefillQKShape&);
void prefill_qk_reference_cuda(float*, const float*, const f16_t*, const PrefillQKShape&, cudaStream_t);
void prefill_qk_batched_cuda(float*, const float*, const f16_t*, const PrefillQKShape&, cudaStream_t);
void prefill_qk_tiled_cuda(float*, const float*, const f16_t*, const PrefillQKShape&, cudaStream_t);
unsigned int prefill_qk_mismatches_cuda(const float*, const float*, const f16_t*, const PrefillQKShape&, cudaStream_t);

struct PrefillPVShape { int rows, start_pos, capacity, heads, kv_heads, head_dim; };
// Diagnostic prototype: 0 original atomic, 1 ordered per-query, 2 ordered batched.
void prefill_pv_cuda(float*, const float*, const f16_t*, const PrefillPVShape&, int, cudaStream_t);
// Same one-warp-per-head arithmetic; optional query rows on grid.y. In-place allowed.
void prefill_softmax_cuda(float*, const float*, const PrefillPVShape&, bool, cudaStream_t);
