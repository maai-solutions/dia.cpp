/**
 * dia.cpp - Inference of DIA 1.6B TTS model in C/C++
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#ifndef DIA_H
#define DIA_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Version information
#define DIA_VERSION_MAJOR 0
#define DIA_VERSION_MINOR 1
#define DIA_VERSION_PATCH 0

// Forward declarations
struct ggml_context;
struct ggml_tensor;

// ============================================================================
// Model Configuration
// ============================================================================

typedef struct {
    // Encoder configuration
    int32_t encoder_hidden_size;      // 1024
    int32_t encoder_layers;           // 12
    int32_t encoder_heads;            // 16
    int32_t encoder_kv_heads;         // 16 (full MHA)
    int32_t encoder_intermediate_size; // 4096
    int32_t encoder_vocab_size;       // 256 (byte-level)
    int32_t encoder_max_seq_len;      // 1024

    // Decoder configuration
    int32_t decoder_hidden_size;      // 2048
    int32_t decoder_layers;           // 18
    int32_t decoder_heads;            // 16
    int32_t decoder_kv_heads;         // 4 (GQA 16:4)
    int32_t decoder_intermediate_size; // 8192
    int32_t decoder_vocab_size;       // 1028 (audio codes 0-1023 + special)
    int32_t decoder_max_seq_len;      // 3072
    int32_t decoder_num_channels;     // 9 (DAC codebook channels)

    // Audio configuration
    int32_t audio_sample_rate;        // 44100 Hz
    int32_t audio_channels;           // 9 parallel codebook channels
    int32_t audio_codebook_size;      // 1024

    // RoPE configuration
    float rope_freq_base;             // 10000.0

    // Normalization
    float rms_norm_eps;               // 1e-6
} dia_config_t;

// ============================================================================
// Model Structure
// ============================================================================

typedef struct {
    dia_config_t config;

    // Model weights (stored in ggml context)
    struct ggml_context* ctx_weights;
    struct ggml_context* ctx_kv_cache;

    // Encoder weights
    struct ggml_tensor* encoder_embed;
    struct ggml_tensor** encoder_layers; // Array of layer weights
    struct ggml_tensor* encoder_norm;

    // Decoder weights
    struct ggml_tensor** decoder_embeds; // 9 channel embeddings
    struct ggml_tensor** decoder_layers; // Array of layer weights
    struct ggml_tensor* decoder_norm;
    struct ggml_tensor* decoder_output;  // Output projection [hidden, 9, vocab]

    // DAC codec
    struct dia_dac_model* dac;

    // Memory buffer for weights
    void* weights_buffer;
    size_t weights_buffer_size;
} dia_model_t;

// ============================================================================
// Generation Parameters
// ============================================================================

typedef struct {
    // Sampling parameters
    float temperature;                // 1.0 = neutral, < 1.0 = more deterministic
    int32_t top_k;                    // 0 = disabled
    float top_p;                      // 0.0-1.0, nucleus sampling

    // Classifier-Free Guidance
    float cfg_scale;                  // 3.0 typical, 1.0 = disabled

    // Generation limits
    int32_t max_tokens;               // Maximum tokens to generate
    bool use_audio_prompt;            // Whether to condition on audio prompt

    // Debugging
    bool verbose;                     // Print generation progress
    int32_t seed;                     // Random seed (-1 = random)
} dia_params_t;

// ============================================================================
// Generation State
// ============================================================================

typedef struct {
    // KV cache for encoder
    struct ggml_tensor** encoder_kv_cache;

    // KV cache for decoder self-attention
    struct ggml_tensor** decoder_self_kv_cache;

    // Generated tokens (9 channels)
    int32_t* generated_tokens; // Shape: [max_len, 9]
    int32_t num_generated;

    // Audio prompt tokens (if used)
    int32_t* prompt_tokens; // Shape: [prompt_len, 9]
    int32_t prompt_len;
} dia_state_t;

// ============================================================================
// Public API
// ============================================================================

/**
 * Get version string
 */
const char* dia_version(void);

/**
 * Load model from GGUF file
 * @param path Path to .gguf model file
 * @return Model handle or NULL on error
 */
dia_model_t* dia_load_model(const char* path);

/**
 * Free model and associated resources
 */
void dia_free_model(dia_model_t* model);

/**
 * Get default generation parameters
 */
dia_params_t dia_default_params(void);

/**
 * Create generation state
 */
dia_state_t* dia_create_state(const dia_model_t* model);

/**
 * Free generation state
 */
void dia_free_state(dia_state_t* state);

/**
 * Generate speech from text
 * @param model Model handle
 * @param params Generation parameters
 * @param text Input text with speaker tags ([S1], [S2])
 * @param audio_prompt Optional audio prompt for voice cloning (can be NULL)
 * @param audio_prompt_len Length of audio prompt in samples
 * @param output_samples Output buffer for generated audio samples
 * @param output_len Length of output buffer, updated with actual length
 * @return 0 on success, negative on error
 */
int dia_generate(
    dia_model_t* model,
    const dia_params_t* params,
    const char* text,
    const float* audio_prompt,
    size_t audio_prompt_len,
    float** output_samples,
    size_t* output_len
);

/**
 * Encode audio to DAC codes
 * @param model Model handle
 * @param audio Input audio samples (44.1kHz mono)
 * @param audio_len Length of audio in samples
 * @param codes Output codes [time, 9 channels]
 * @param codes_len Output length in timesteps
 * @return 0 on success, negative on error
 */
int dia_encode_audio(
    const dia_model_t* model,
    const float* audio,
    size_t audio_len,
    int32_t** codes,
    size_t* codes_len
);

/**
 * Decode DAC codes to audio
 * @param model Model handle
 * @param codes Input codes [time, 9 channels]
 * @param codes_len Length in timesteps
 * @param audio Output audio samples (44.1kHz mono)
 * @param audio_len Output length in samples
 * @return 0 on success, negative on error
 */
int dia_decode_audio(
    const dia_model_t* model,
    const int32_t* codes,
    size_t codes_len,
    float** audio,
    size_t* audio_len
);

/**
 * Get last error message
 */
const char* dia_get_error(void);

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Load audio file (WAV/MP3)
 * @param path Path to audio file
 * @param samples Output samples buffer
 * @param num_samples Output number of samples
 * @param sample_rate Output sample rate
 * @return 0 on success, negative on error
 */
int dia_load_audio_file(
    const char* path,
    float** samples,
    size_t* num_samples,
    int32_t* sample_rate
);

/**
 * Save audio file (WAV)
 * @param path Path to output file
 * @param samples Input samples
 * @param num_samples Number of samples
 * @param sample_rate Sample rate
 * @return 0 on success, negative on error
 */
int dia_save_audio_file(
    const char* path,
    const float* samples,
    size_t num_samples,
    int32_t sample_rate
);

#ifdef __cplusplus
}
#endif

#endif // DIA_H
