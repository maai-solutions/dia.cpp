/**
 * dia_attention.h - Attention mechanisms (self-attention, cross-attention, KV cache)
 */

#ifndef DIA_ATTENTION_H
#define DIA_ATTENTION_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_context;
struct ggml_tensor;

// Self-attention with optional KV cache
struct ggml_tensor* dia_self_attention(
    struct ggml_context* ctx,
    struct ggml_tensor* x,              // Input [batch, seq_len, hidden]
    struct ggml_tensor* q_weight,       // Query projection
    struct ggml_tensor* k_weight,       // Key projection
    struct ggml_tensor* v_weight,       // Value projection
    struct ggml_tensor* o_weight,       // Output projection
    int32_t n_heads,                    // Number of attention heads
    int32_t n_kv_heads,                 // Number of KV heads (GQA)
    int32_t n_past,                     // Position in sequence
    bool causal,                        // Apply causal masking
    struct ggml_tensor** kv_cache       // KV cache (can be NULL)
);

// Cross-attention (decoder attending to encoder)
struct ggml_tensor* dia_cross_attention(
    struct ggml_context* ctx,
    struct ggml_tensor* x,              // Decoder input [batch, seq_len, hidden]
    struct ggml_tensor* encoder_hidden, // Encoder output [batch, enc_len, enc_hidden]
    struct ggml_tensor* q_weight,       // Query projection
    struct ggml_tensor* k_weight,       // Key projection
    struct ggml_tensor* v_weight,       // Value projection
    struct ggml_tensor* o_weight,       // Output projection
    int32_t n_heads,                    // Number of attention heads
    int32_t n_kv_heads,                 // Number of KV heads
    struct ggml_tensor** kv_cache       // KV cache (can be NULL)
);

#ifdef __cplusplus
}
#endif

#endif // DIA_ATTENTION_H
