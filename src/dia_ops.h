/**
 * dia_ops.h - Fundamental operations (RoPE, RMSNorm, etc.)
 */

#ifndef DIA_OPS_H
#define DIA_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_context;
struct ggml_tensor;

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

// Grouped Query Attention key/value repetition
struct ggml_tensor* dia_repeat_kv(
    struct ggml_context* ctx,
    struct ggml_tensor* kv,
    int32_t n_rep
);

#ifdef __cplusplus
}
#endif

#endif // DIA_OPS_H
