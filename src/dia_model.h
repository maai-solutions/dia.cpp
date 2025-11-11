/**
 * dia_model.h - DIA model architecture (encoder, decoder, layers)
 */

#ifndef DIA_MODEL_H
#define DIA_MODEL_H

#include "dia.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_context;
struct ggml_tensor;

// Forward encoder pass
struct ggml_tensor* dia_encoder_forward(
    const dia_model_t* model,
    struct ggml_context* ctx,
    struct ggml_tensor* input_tokens,
    bool use_cache
);

// Forward decoder pass (single timestep)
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
