#pragma once
#include <cuda_runtime_api.h>

// Experimental FFN only: signed INT8 weights, positive FP32 per-output scale,
// FP32 activations/accumulation/output. reference=true consumes materialized
// FP32 dequantized weights, with the same lane mapping and reduction order.
void ffn_w8a32_linear_cuda(float* y, const float* x, const void* w,
    const float* scales, int rows, int in, int out, bool reference,
    cudaStream_t stream);
void ffn_w8a32_swiglu_cuda(float* y, const float* x, const void* w1,
    const void* w3, const float* s1, const float* s3, int in, int out,
    bool reference, cudaStream_t stream);
void ffn_w8a32_down_cuda(float* residual, const float* x, const void* w,
    const float* scales, int in, int out, bool reference, cudaStream_t stream);
// Standalone timing control: the existing FP16 decode FFN kernels, unchanged.
void ffn_w16_decode_control_cuda(float* residual, float* hidden, const float* x,
    const void* w1, const void* w2, const void* w3, int dim, int middle, cudaStream_t stream);
