/**
 * dia_attention.cpp - Attention mechanisms implementation
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#include "dia_attention.h"
#include "dia_ops.h"
#include "ggml.h"
#include <cmath>
#include <cstring>

// Self-attention with optional KV cache and causal masking
struct ggml_tensor* dia_self_attention(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* q_weight,
    struct ggml_tensor* k_weight,
    struct ggml_tensor* v_weight,
    struct ggml_tensor* o_weight,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t n_past,
    bool causal,
    struct ggml_tensor** kv_cache
) {
    const int64_t batch_size = x->ne[2];
    const int64_t seq_len = x->ne[1];
    const int64_t hidden_dim = x->ne[0];
    const int64_t head_dim = hidden_dim / n_heads;

    // Project to Q, K, V
    // Q: [batch, seq_len, hidden_dim] -> [batch, seq_len, n_heads, head_dim]
    struct ggml_tensor* q = ggml_mul_mat(ctx, q_weight, x);
    struct ggml_tensor* k = ggml_mul_mat(ctx, k_weight, x);
    struct ggml_tensor* v = ggml_mul_mat(ctx, v_weight, x);

    // Reshape for multi-head attention
    // [batch, seq_len, hidden_dim] -> [batch, seq_len, n_heads, head_dim]
    q = ggml_reshape_4d(ctx, q, head_dim, n_heads, seq_len, batch_size);
    k = ggml_reshape_4d(ctx, k, head_dim, n_kv_heads, seq_len, batch_size);
    v = ggml_reshape_4d(ctx, v, head_dim, n_kv_heads, seq_len, batch_size);

    // Permute to [batch, n_heads, seq_len, head_dim]
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

    // Apply RoPE position embeddings to Q and K
    q = dia_rope(ctx, q, n_past, head_dim, 0, 10000.0f);
    k = dia_rope(ctx, k, n_past, head_dim, 0, 10000.0f);

    // Handle KV cache if provided
    if (kv_cache && kv_cache[0] && kv_cache[1]) {
        // Concatenate with cached K, V
        k = ggml_concat(ctx, kv_cache[0], k);
        v = ggml_concat(ctx, kv_cache[1], v);

        // Update cache
        kv_cache[0] = k;
        kv_cache[1] = v;
    }

    // Grouped Query Attention: repeat KV heads if needed
    if (n_kv_heads < n_heads) {
        int32_t n_rep = n_heads / n_kv_heads;
        k = dia_repeat_kv(ctx, k, n_rep);
        v = dia_repeat_kv(ctx, v, n_rep);
    }

    // Compute attention scores: Q @ K^T / sqrt(head_dim)
    // [batch, n_heads, seq_len, head_dim] @ [batch, n_heads, head_dim, kv_len]
    // -> [batch, n_heads, seq_len, kv_len]
    struct ggml_tensor* scores = ggml_mul_mat(ctx, k, q);

    // Scale by 1/sqrt(head_dim)
    float scale = 1.0f / sqrtf((float)head_dim);
    scores = ggml_scale(ctx, scores, scale);

    // Apply causal mask if needed
    if (causal) {
        int32_t kv_len = k->ne[2];  // Length of K/V (including cache)
        struct ggml_tensor* mask = dia_causal_mask(ctx, n_past, seq_len, kv_len);
        scores = dia_apply_mask(ctx, scores, mask, true);
    }

    // Softmax over key dimension
    struct ggml_tensor* attn_weights = ggml_soft_max(ctx, scores);

    // Apply attention: attn_weights @ V
    // [batch, n_heads, seq_len, kv_len] @ [batch, n_heads, kv_len, head_dim]
    // -> [batch, n_heads, seq_len, head_dim]
    struct ggml_tensor* attn_output = ggml_mul_mat(ctx, v, attn_weights);

    // Permute back: [batch, n_heads, seq_len, head_dim] -> [batch, seq_len, n_heads, head_dim]
    attn_output = ggml_cont(ctx, ggml_permute(ctx, attn_output, 0, 2, 1, 3));

    // Reshape to [batch, seq_len, hidden_dim]
    attn_output = ggml_reshape_3d(ctx, attn_output, hidden_dim, seq_len, batch_size);

    // Output projection
    struct ggml_tensor* output = ggml_mul_mat(ctx, o_weight, attn_output);

    return output;
}

// Cross-attention (decoder attending to encoder)
struct ggml_tensor* dia_cross_attention(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* encoder_hidden,
    struct ggml_tensor* q_weight,
    struct ggml_tensor* k_weight,
    struct ggml_tensor* v_weight,
    struct ggml_tensor* o_weight,
    int32_t n_heads,
    int32_t n_kv_heads,
    struct ggml_tensor** kv_cache
) {
    const int64_t batch_size = x->ne[2];
    const int64_t seq_len = x->ne[1];
    const int64_t hidden_dim = x->ne[0];
    const int64_t head_dim = hidden_dim / n_heads;

    const int64_t enc_seq_len = encoder_hidden->ne[1];
    const int64_t enc_hidden_dim = encoder_hidden->ne[0];

    // Query from decoder input
    struct ggml_tensor* q = ggml_mul_mat(ctx, q_weight, x);

    // Key and Value from encoder hidden states
    struct ggml_tensor* k;
    struct ggml_tensor* v;

    // Check if we can use cached encoder K/V (computed once for entire generation)
    if (kv_cache && kv_cache[0] && kv_cache[1]) {
        k = kv_cache[0];
        v = kv_cache[1];
    } else {
        // Compute K, V from encoder hidden states
        k = ggml_mul_mat(ctx, k_weight, encoder_hidden);
        v = ggml_mul_mat(ctx, v_weight, encoder_hidden);

        // Reshape for multi-head attention
        k = ggml_reshape_4d(ctx, k, head_dim, n_kv_heads, enc_seq_len, batch_size);
        v = ggml_reshape_4d(ctx, v, head_dim, n_kv_heads, enc_seq_len, batch_size);

        // Permute to [batch, n_heads, seq_len, head_dim]
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

        // Cache encoder K/V for reuse
        if (kv_cache) {
            kv_cache[0] = k;
            kv_cache[1] = v;
        }
    }

    // Reshape Q for multi-head attention
    q = ggml_reshape_4d(ctx, q, head_dim, n_heads, seq_len, batch_size);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));

    // Grouped Query Attention: repeat KV heads if needed
    if (n_kv_heads < n_heads) {
        int32_t n_rep = n_heads / n_kv_heads;
        k = dia_repeat_kv(ctx, k, n_rep);
        v = dia_repeat_kv(ctx, v, n_rep);
    }

    // Compute attention scores: Q @ K^T / sqrt(head_dim)
    struct ggml_tensor* scores = ggml_mul_mat(ctx, k, q);

    // Scale by 1/sqrt(head_dim)
    float scale = 1.0f / sqrtf((float)head_dim);
    scores = ggml_scale(ctx, scores, scale);

    // No causal mask for cross-attention (decoder can attend to all encoder positions)

    // Softmax over key dimension
    struct ggml_tensor* attn_weights = ggml_soft_max(ctx, scores);

    // Apply attention: attn_weights @ V
    struct ggml_tensor* attn_output = ggml_mul_mat(ctx, v, attn_weights);

    // Permute back: [batch, n_heads, seq_len, head_dim] -> [batch, seq_len, n_heads, head_dim]
    attn_output = ggml_cont(ctx, ggml_permute(ctx, attn_output, 0, 2, 1, 3));

    // Reshape to [batch, seq_len, hidden_dim]
    attn_output = ggml_reshape_3d(ctx, attn_output, hidden_dim, seq_len, batch_size);

    // Output projection
    struct ggml_tensor* output = ggml_mul_mat(ctx, o_weight, attn_output);

    return output;
}
