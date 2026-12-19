#pragma once
#include "codec.h"
#include <cuda_runtime_api.h>

// Experimental Q=FP32, KV=FP16, accumulation/output=FP32 decode attention.
// Existing cache layout [capacity,kv_heads,head_dim]; no cache mutation.
struct DecodeAttentionShape { int length, capacity, heads, kv_heads, head_dim; };
size_t decode_attention_workspace_floats(const DecodeAttentionShape&, int splits);
void decode_attention_cuda(float* out, const float* q, const f16_t* k, const f16_t* v,
                           float* workspace, const DecodeAttentionShape&, int splits,
                           cudaStream_t);
struct CudaGraph;
void decode_attention_graph_cuda(CudaGraph&, const std::string& key, float* out,
                                 const float* q, const f16_t* k, const f16_t* v,
                                 float* workspace, const DecodeAttentionShape&, int splits,
                                 cudaStream_t);
