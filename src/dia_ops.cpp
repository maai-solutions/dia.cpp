/**
 * dia_ops.cpp - Fundamental operations implementation
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#include "dia_ops.h"
#include "ggml.h"
#include <cmath>
#include <cstring>

// RoPE (Rotary Position Embeddings)
struct ggml_tensor* dia_rope(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    int32_t n_past,
    int32_t n_rot,
    int32_t mode,
    float freq_base
) {
    // Use ggml's built-in RoPE implementation
    // mode: 0 = normal, 1 = neox (interleaved), 2 = glm
    return ggml_rope_ext(
        ctx,
        x,
        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, x->ne[2]), // position ids
        n_past,
        n_rot,
        mode,
        0,          // n_ctx (0 = use from tensor)
        freq_base,
        1.0f,       // freq_scale
        0.0f,       // ext_factor
        0.0f,       // attn_factor
        0.0f        // beta_fast
    );
}

// RMS Normalization
struct ggml_tensor* dia_rms_norm(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* weight,
    float eps
) {
    // RMSNorm: x / sqrt(mean(x^2) + eps) * weight
    struct ggml_tensor* normed = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, normed, weight);
}

// SiLU activation (Swish): x * sigmoid(x)
struct ggml_tensor* dia_silu(
    struct ggml_context* ctx,
    struct ggml_tensor* x
) {
    return ggml_silu(ctx, x);
}

// Repeat KV heads for Grouped Query Attention
// Expands KV from n_kv_heads to n_heads by repeating
struct ggml_tensor* dia_repeat_kv(
    struct ggml_context* ctx,
    struct ggml_tensor* kv,
    int32_t n_rep
) {
    if (n_rep == 1) {
        return kv;
    }

    // Input shape: [n_kv_heads, head_dim, seq_len, batch]
    // Output shape: [n_heads, head_dim, seq_len, batch]
    // Where n_heads = n_kv_heads * n_rep

    // Use ggml_repeat to duplicate along the head dimension
    struct ggml_tensor* repeated = ggml_repeat(ctx, kv,
        ggml_new_tensor_4d(ctx, kv->type,
            kv->ne[0],           // head_dim
            kv->ne[1],           // seq_len
            kv->ne[2] * n_rep,   // n_heads = n_kv_heads * n_rep
            kv->ne[3]            // batch
        )
    );

    return repeated;
}

// DenseGeneral operation (generalized matrix multiplication)
// Maps PyTorch's tensordot-style operations to ggml matrix multiply
struct ggml_tensor* dia_dense_general(
    struct ggml_context* ctx,
    struct ggml_tensor* input,
    struct ggml_tensor* weight,
    bool transpose_weight
) {
    // Standard matrix multiply
    if (transpose_weight) {
        // weight is already in correct format for ggml_mul_mat
        return ggml_mul_mat(ctx, weight, input);
    } else {
        // Need to transpose weight first
        struct ggml_tensor* weight_t = ggml_cont(ctx, ggml_transpose(ctx, weight));
        return ggml_mul_mat(ctx, weight_t, input);
    }
}

// Causal mask for attention (upper triangular mask)
struct ggml_tensor* dia_causal_mask(
    struct ggml_context* ctx,
    int32_t n_past,
    int32_t n_tokens,
    int32_t n_ctx
) {
    // Create mask: 0 for allowed positions, -inf for masked positions
    struct ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ctx, n_tokens);

    // ggml has built-in support for this via ggml_diag_mask_inf
    return ggml_diag_mask_inf(ctx, mask, n_past);
}

// Apply attention mask with ALiBi-style position bias (optional)
struct ggml_tensor* dia_apply_mask(
    struct ggml_context* ctx,
    struct ggml_tensor* scores,
    struct ggml_tensor* mask,
    bool causal
) {
    if (causal) {
        // Apply causal mask: -inf for future positions
        return ggml_add(ctx, scores, mask);
    } else {
        // No mask needed (cross-attention)
        return scores;
    }
}

// Softmax with optional mask
struct ggml_tensor* dia_softmax(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* mask
) {
    if (mask) {
        x = ggml_add(ctx, x, mask);
    }
    return ggml_soft_max(ctx, x);
}

// Layer normalization (alternative to RMSNorm, if needed)
struct ggml_tensor* dia_layer_norm(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* weight,
    struct ggml_tensor* bias,
    float eps
) {
    struct ggml_tensor* normed = ggml_norm(ctx, x, eps);
    normed = ggml_mul(ctx, normed, weight);
    if (bias) {
        normed = ggml_add(ctx, normed, bias);
    }
    return normed;
}

// GELU activation (alternative to SiLU, if needed)
struct ggml_tensor* dia_gelu(
    struct ggml_context* ctx,
    struct ggml_tensor* x
) {
    return ggml_gelu(ctx, x);
}
