/**
 * dia_model.cpp - DIA model architecture implementation
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#include "dia_model.h"
#include "dia_ops.h"
#include "dia_attention.h"
#include "ggml.h"
#include <cstring>

// ============================================================================
// MLP Block
// ============================================================================

// SiLU-gated MLP: down(silu(gate(x)) * up(x))
struct ggml_tensor* dia_mlp(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* gate_weight,
    struct ggml_tensor* up_weight,
    struct ggml_tensor* down_weight
) {
    // Gate path: gate(x) -> SiLU
    struct ggml_tensor* gate = ggml_mul_mat(ctx, gate_weight, x);
    gate = dia_silu(ctx, gate);

    // Up path: up(x)
    struct ggml_tensor* up = ggml_mul_mat(ctx, up_weight, x);

    // Element-wise multiply: silu(gate(x)) * up(x)
    struct ggml_tensor* gated = ggml_mul(ctx, gate, up);

    // Down projection: down(gated)
    struct ggml_tensor* output = ggml_mul_mat(ctx, down_weight, gated);

    return output;
}

// ============================================================================
// Encoder Layer
// ============================================================================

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
) {
    // Self-attention block with pre-norm
    struct ggml_tensor* attn_input = dia_rms_norm(ctx, x, attn_norm_weight, rms_norm_eps);

    struct ggml_tensor* attn_output = dia_self_attention(
        ctx,
        attn_input,
        q_weight,
        k_weight,
        v_weight,
        o_weight,
        n_heads,
        n_kv_heads,
        n_past,
        true,  // causal masking
        kv_cache
    );

    // Residual connection
    x = ggml_add(ctx, x, attn_output);

    // Feed-forward block with pre-norm
    struct ggml_tensor* ffn_input = dia_rms_norm(ctx, x, ffn_norm_weight, rms_norm_eps);

    struct ggml_tensor* ffn_output = dia_mlp(
        ctx,
        ffn_input,
        gate_weight,
        up_weight,
        down_weight
    );

    // Residual connection
    x = ggml_add(ctx, x, ffn_output);

    return x;
}

// ============================================================================
// Decoder Layer
// ============================================================================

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
) {
    // Self-attention block with pre-norm
    struct ggml_tensor* attn_input = dia_rms_norm(ctx, x, attn_norm_weight, rms_norm_eps);

    struct ggml_tensor* self_attn_output = dia_self_attention(
        ctx,
        attn_input,
        self_q_weight,
        self_k_weight,
        self_v_weight,
        self_o_weight,
        n_heads,
        n_kv_heads,
        n_past,
        true,  // causal masking
        self_kv_cache
    );

    // Residual connection
    x = ggml_add(ctx, x, self_attn_output);

    // Cross-attention block with pre-norm
    struct ggml_tensor* cross_attn_input = dia_rms_norm(ctx, x, cross_attn_norm_weight, rms_norm_eps);

    struct ggml_tensor* cross_attn_output = dia_cross_attention(
        ctx,
        cross_attn_input,
        encoder_hidden,
        cross_q_weight,
        cross_k_weight,
        cross_v_weight,
        cross_o_weight,
        n_heads,
        n_heads,  // Cross-attention uses full MHA (no GQA)
        cross_kv_cache
    );

    // Residual connection
    x = ggml_add(ctx, x, cross_attn_output);

    // Feed-forward block with pre-norm
    struct ggml_tensor* ffn_input = dia_rms_norm(ctx, x, ffn_norm_weight, rms_norm_eps);

    struct ggml_tensor* ffn_output = dia_mlp(
        ctx,
        ffn_input,
        gate_weight,
        up_weight,
        down_weight
    );

    // Residual connection
    x = ggml_add(ctx, x, ffn_output);

    return x;
}

// ============================================================================
// Full Encoder Forward Pass
// ============================================================================

struct ggml_tensor* dia_encoder_forward(
    const dia_model_t* model,
    struct ggml_context* ctx,
    struct ggml_tensor* input_tokens,
    bool use_cache
) {
    const dia_config_t* config = &model->config;

    // Embedding lookup
    // input_tokens: [batch, seq_len] -> [batch, seq_len, hidden_dim]
    struct ggml_tensor* x = ggml_get_rows(ctx, model->encoder_embed, input_tokens);

    // Process through 12 encoder layers
    for (int32_t i = 0; i < config->encoder_layers; i++) {
        // Get layer weights (these would be stored in model->encoder_layers[i])
        // For now, this is a skeleton - actual weight loading comes in Phase 3.4

        struct ggml_tensor** kv_cache = use_cache ? &model->encoder_layers[i] : NULL;

        x = dia_encoder_layer(
            ctx,
            x,
            NULL,  // attn_norm_weight - TODO: load from model
            NULL,  // q_weight
            NULL,  // k_weight
            NULL,  // v_weight
            NULL,  // o_weight
            NULL,  // ffn_norm_weight
            NULL,  // gate_weight
            NULL,  // up_weight
            NULL,  // down_weight
            config->encoder_heads,
            config->encoder_kv_heads,
            0,     // n_past (encoder processes full sequence)
            config->rms_norm_eps,
            kv_cache
        );
    }

    // Final layer norm
    x = dia_rms_norm(ctx, x, model->encoder_norm, config->rms_norm_eps);

    return x;
}

// ============================================================================
// Full Decoder Forward Pass
// ============================================================================

struct ggml_tensor* dia_decoder_forward(
    const dia_model_t* model,
    struct ggml_context* ctx,
    struct ggml_tensor* input_codes,
    struct ggml_tensor* encoder_hidden,
    int32_t position,
    bool use_cache
) {
    const dia_config_t* config = &model->config;

    // Multi-channel embedding lookup
    // input_codes: [batch, 9] (9 channels)
    // Sum embeddings from all 9 channels
    struct ggml_tensor* x = NULL;

    for (int32_t ch = 0; ch < config->decoder_num_channels; ch++) {
        // Get tokens for this channel: [batch, 1]
        struct ggml_tensor* channel_tokens = ggml_view_1d(
            ctx,
            input_codes,
            input_codes->ne[0],
            ch * sizeof(int32_t)
        );

        // Lookup embedding for this channel
        struct ggml_tensor* channel_emb = ggml_get_rows(
            ctx,
            model->decoder_embeds[ch],
            channel_tokens
        );

        // Sum embeddings
        if (x == NULL) {
            x = channel_emb;
        } else {
            x = ggml_add(ctx, x, channel_emb);
        }
    }

    // Process through 18 decoder layers
    for (int32_t i = 0; i < config->decoder_layers; i++) {
        // Get layer weights and caches
        struct ggml_tensor** self_kv_cache = use_cache ? &model->decoder_layers[i] : NULL;
        struct ggml_tensor** cross_kv_cache = use_cache ? &model->decoder_layers[i + config->decoder_layers] : NULL;

        x = dia_decoder_layer(
            ctx,
            x,
            encoder_hidden,
            NULL,  // attn_norm_weight - TODO: load from model
            NULL,  // self_q_weight
            NULL,  // self_k_weight
            NULL,  // self_v_weight
            NULL,  // self_o_weight
            NULL,  // cross_attn_norm_weight
            NULL,  // cross_q_weight
            NULL,  // cross_k_weight
            NULL,  // cross_v_weight
            NULL,  // cross_o_weight
            NULL,  // ffn_norm_weight
            NULL,  // gate_weight
            NULL,  // up_weight
            NULL,  // down_weight
            config->decoder_heads,
            config->decoder_kv_heads,
            position,
            config->rms_norm_eps,
            self_kv_cache,
            cross_kv_cache
        );
    }

    // Final layer norm
    x = dia_rms_norm(ctx, x, model->decoder_norm, config->rms_norm_eps);

    // Output projection to vocab logits for 9 channels
    // [batch, 1, hidden_dim] -> [batch, 1, 9, vocab_size]
    struct ggml_tensor* logits = ggml_mul_mat(ctx, model->decoder_output, x);

    // Reshape to [batch, 9, vocab_size]
    logits = ggml_reshape_3d(
        ctx,
        logits,
        config->decoder_vocab_size,
        config->decoder_num_channels,
        logits->ne[2]
    );

    return logits;
}
