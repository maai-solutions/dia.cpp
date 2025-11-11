/**
 * dac.h - Descript Audio Codec (DAC) implementation
 */

#ifndef DIA_DAC_H
#define DIA_DAC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_context;
struct ggml_tensor;

// DAC configuration
typedef struct {
    int32_t sample_rate;          // 44100 Hz
    int32_t encoder_dim;          // 64
    int32_t encoder_rates[4];     // [8, 8, 8, 8] - downsampling rates
    int32_t latent_dim;           // 512
    int32_t n_codebooks;          // 9
    int32_t codebook_size;        // 1024
    int32_t codebook_dim;         // 8
    int32_t decoder_dim;          // 1536
    int32_t decoder_rates[4];     // [8, 8, 8, 8] - upsampling rates
} dia_dac_config_t;

// DAC model structure
typedef struct dia_dac_model {
    dia_dac_config_t config;

    // Encoder weights
    struct ggml_tensor* encoder_conv_in;
    struct ggml_tensor** encoder_blocks;  // Residual blocks
    struct ggml_tensor* encoder_conv_out;

    // Quantizer
    struct ggml_tensor* quantizer_codebooks; // [n_codebooks, codebook_size, codebook_dim]
    struct ggml_tensor* quantizer_proj_in;
    struct ggml_tensor* quantizer_proj_out;

    // Decoder weights
    struct ggml_tensor* decoder_conv_in;
    struct ggml_tensor** decoder_blocks;  // Residual blocks
    struct ggml_tensor* decoder_conv_out;

    // GGML context
    struct ggml_context* ctx;
    void* weights_buffer;
    size_t weights_buffer_size;
} dia_dac_model_t;

/**
 * Load DAC model from GGUF file
 * @param path Path to DAC GGUF file
 * @return DAC model or NULL on error
 */
dia_dac_model_t* dia_dac_load(const char* path);

/**
 * Free DAC model
 */
void dia_dac_free(dia_dac_model_t* dac);

/**
 * Encode audio to codebook indices
 * @param dac DAC model
 * @param audio Input audio samples [num_samples]
 * @param num_samples Number of samples
 * @param codes Output codes [time_steps, n_codebooks] (allocated by function)
 * @param time_steps Output number of time steps
 * @return 0 on success, negative on error
 */
int dia_dac_encode(
    const dia_dac_model_t* dac,
    const float* audio,
    size_t num_samples,
    int32_t** codes,
    size_t* time_steps
);

/**
 * Decode codebook indices to audio
 * @param dac DAC model
 * @param codes Input codes [time_steps, n_codebooks]
 * @param time_steps Number of time steps
 * @param audio Output audio samples (allocated by function)
 * @param num_samples Output number of samples
 * @return 0 on success, negative on error
 */
int dia_dac_decode(
    const dia_dac_model_t* dac,
    const int32_t* codes,
    size_t time_steps,
    float** audio,
    size_t* num_samples
);

#ifdef __cplusplus
}
#endif

#endif // DIA_DAC_H
