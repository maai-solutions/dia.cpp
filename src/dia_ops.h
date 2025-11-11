/**
 * dia_ops.h - Fundamental operations (RoPE, RMSNorm, etc.)
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#ifndef DIA_OPS_H
#define DIA_OPS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_context;
struct ggml_tensor;

// ============================================================================
// Core Operations
// ============================================================================

// RoPE (Rotary Position Embeddings)
struct ggml_tensor* dia_rope(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    int32_t n_past,
    int32_t n_rot,
    int32_t mode,
    float freq_base
);

// RMS Normalization
struct ggml_tensor* dia_rms_norm(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* weight,
    float eps
);

// SiLU activation (x * sigmoid(x))
struct ggml_tensor* dia_silu(
    struct ggml_context* ctx,
    struct ggml_tensor* x
);

// GELU activation (alternative to SiLU)
struct ggml_tensor* dia_gelu(
    struct ggml_context* ctx,
    struct ggml_tensor* x
);

// Layer normalization (alternative to RMSNorm)
struct ggml_tensor* dia_layer_norm(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* weight,
    struct ggml_tensor* bias,
    float eps
);

// ============================================================================
// Attention Utilities
// ============================================================================

// Grouped Query Attention key/value repetition
struct ggml_tensor* dia_repeat_kv(
    struct ggml_context* ctx,
    struct ggml_tensor* kv,
    int32_t n_rep
);

// Causal mask for attention (upper triangular mask)
struct ggml_tensor* dia_causal_mask(
    struct ggml_context* ctx,
    int32_t n_past,
    int32_t n_tokens,
    int32_t n_ctx
);

// Apply attention mask
struct ggml_tensor* dia_apply_mask(
    struct ggml_context* ctx,
    struct ggml_tensor* scores,
    struct ggml_tensor* mask,
    bool causal
);

// Softmax with optional mask
struct ggml_tensor* dia_softmax(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* mask
);

// ============================================================================
// Matrix Operations
// ============================================================================

// DenseGeneral operation (generalized matrix multiplication)
struct ggml_tensor* dia_dense_general(
    struct ggml_context* ctx,
    struct ggml_tensor* input,
    struct ggml_tensor* weight,
    bool transpose_weight
);

#ifdef __cplusplus
}
#endif

#endif // DIA_OPS_H
