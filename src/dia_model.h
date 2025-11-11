/**
 * dia_model.h - DIA model architecture (encoder, decoder, layers)
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#ifndef DIA_MODEL_H
#define DIA_MODEL_H

#include "dia.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_context;
struct ggml_tensor;

// ============================================================================
// Layer-level Operations
// ============================================================================

// MLP block with SiLU gating (used in both encoder and decoder)
struct ggml_tensor* dia_mlp(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* gate_weight,
    struct ggml_tensor* up_weight,
    struct ggml_tensor* down_weight
);

// Encoder layer (self-attention + MLP)
struct ggml_tensor* dia_encoder_layer(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* attn_norm_weight,
    struct ggml_tensor* q_weight,
    struct ggml_tensor* k_weight,
    struct ggml_tensor* v_weight,
    struct ggml_tensor* o_weight,
    struct ggml_tensor* ffn_norm_weight,
    struct ggml_tensor* gate_weight,
    struct ggml_tensor* up_weight,
    struct ggml_tensor* down_weight,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t n_past,
    float rms_norm_eps,
    struct ggml_tensor** kv_cache
);

// Decoder layer (self-attention + cross-attention + MLP)
struct ggml_tensor* dia_decoder_layer(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* encoder_hidden,
    struct ggml_tensor* attn_norm_weight,
    struct ggml_tensor* self_q_weight,
    struct ggml_tensor* self_k_weight,
    struct ggml_tensor* self_v_weight,
    struct ggml_tensor* self_o_weight,
    struct ggml_tensor* cross_attn_norm_weight,
    struct ggml_tensor* cross_q_weight,
    struct ggml_tensor* cross_k_weight,
    struct ggml_tensor* cross_v_weight,
    struct ggml_tensor* cross_o_weight,
    struct ggml_tensor* ffn_norm_weight,
    struct ggml_tensor* gate_weight,
    struct ggml_tensor* up_weight,
    struct ggml_tensor* down_weight,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t n_past,
    float rms_norm_eps,
    struct ggml_tensor** self_kv_cache,
    struct ggml_tensor** cross_kv_cache
);

// ============================================================================
// Full Model Operations
// ============================================================================

// Forward encoder pass (full 12 layers)
struct ggml_tensor* dia_encoder_forward(
    const dia_model_t* model,
    struct ggml_context* ctx,
    struct ggml_tensor* input_tokens,
    bool use_cache
);

// Forward decoder pass (full 18 layers, single timestep)
struct ggml_tensor* dia_decoder_forward(
    const dia_model_t* model,
    struct ggml_context* ctx,
    struct ggml_tensor* input_codes,      // [batch, 9]
    struct ggml_tensor* encoder_hidden,   // [batch, seq_len, hidden]
    int32_t position,
    bool use_cache
);

#ifdef __cplusplus
}
#endif

#endif // DIA_MODEL_H
