/**
 * dia.cpp - Main implementation
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#include "dia.h"
#include "dia_model.h"
#include "dia_ops.h"
#include "dac.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

// Forward declaration of GGUF loader
extern dia_model_t* dia_gguf_load(const char* path);

// Thread-local error message
static __thread char g_error_msg[256] = {0};

static void dia_set_error(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(g_error_msg, sizeof(g_error_msg), fmt, args);
    va_end(args);
}

const char* dia_version(void) {
    static char version[32];
    snprintf(version, sizeof(version), "%d.%d.%d",
             DIA_VERSION_MAJOR, DIA_VERSION_MINOR, DIA_VERSION_PATCH);
    return version;
}

dia_model_t* dia_load_model(const char* path) {
    if (!path) {
        dia_set_error("Model path is NULL");
        return NULL;
    }

    printf("Loading DIA model from: %s\n", path);

    // Load GGUF file
    dia_model_t* model = dia_gguf_load(path);
    if (!model) {
        dia_set_error("Failed to load GGUF model");
        return NULL;
    }

    // TODO: Load DAC codec (separate file)
    // model->dac = dia_dac_load("dac_44khz.gguf");

    printf("Model loaded successfully\n");
    return model;
}

void dia_free_model(dia_model_t* model) {
    if (!model) {
        return;
    }

    // Free DAC codec
    if (model->dac) {
        dia_dac_free(model->dac);
    }

    // Free GGML contexts
    if (model->ctx_weights) {
        // TODO: Free ggml context
    }

    if (model->ctx_kv_cache) {
        // TODO: Free ggml context
    }

    // Free weights buffer
    if (model->weights_buffer) {
        free(model->weights_buffer);
    }

    free(model);
}

dia_params_t dia_default_params(void) {
    dia_params_t params = {0};
    params.temperature = 1.0f;
    params.top_k = 50;
    params.top_p = 0.95f;
    params.cfg_scale = 3.0f;
    params.max_tokens = 3000;
    params.use_audio_prompt = false;
    params.verbose = false;
    params.seed = -1;
    return params;
}

dia_state_t* dia_create_state(const dia_model_t* model) {
    if (!model) {
        dia_set_error("Model is NULL");
        return NULL;
    }

    dia_state_t* state = (dia_state_t*)calloc(1, sizeof(dia_state_t));
    if (!state) {
        dia_set_error("Failed to allocate state");
        return NULL;
    }

    // TODO: Allocate KV caches and token buffers

    return state;
}

void dia_free_state(dia_state_t* state) {
    if (!state) {
        return;
    }

    // Free token buffers
    if (state->generated_tokens) {
        free(state->generated_tokens);
    }

    if (state->prompt_tokens) {
        free(state->prompt_tokens);
    }

    // TODO: Free KV caches

    free(state);
}

int dia_generate(
    dia_model_t* model,
    const dia_params_t* params,
    const char* text,
    const float* audio_prompt,
    size_t audio_prompt_len,
    float** output_samples,
    size_t* output_len
) {
    if (!model || !params || !text || !output_samples || !output_len) {
        dia_set_error("Invalid arguments to dia_generate");
        return -1;
    }

    // TODO: Implement generation pipeline
    dia_set_error("Generation not yet implemented");
    return -1;
}

int dia_encode_audio(
    const dia_model_t* model,
    const float* audio,
    size_t audio_len,
    int32_t** codes,
    size_t* codes_len
) {
    if (!model || !audio || !codes || !codes_len) {
        dia_set_error("Invalid arguments to dia_encode_audio");
        return -1;
    }

    if (!model->dac) {
        dia_set_error("DAC codec not loaded");
        return -1;
    }

    // TODO: Call DAC encoder
    dia_set_error("Audio encoding not yet implemented");
    return -1;
}

int dia_decode_audio(
    const dia_model_t* model,
    const int32_t* codes,
    size_t codes_len,
    float** audio,
    size_t* audio_len
) {
    if (!model || !codes || !audio || !audio_len) {
        dia_set_error("Invalid arguments to dia_decode_audio");
        return -1;
    }

    if (!model->dac) {
        dia_set_error("DAC codec not loaded");
        return -1;
    }

    // TODO: Call DAC decoder
    dia_set_error("Audio decoding not yet implemented");
    return -1;
}

const char* dia_get_error(void) {
    return g_error_msg;
}

int dia_load_audio_file(
    const char* path,
    float** samples,
    size_t* num_samples,
    int32_t* sample_rate
) {
    if (!path || !samples || !num_samples || !sample_rate) {
        dia_set_error("Invalid arguments to dia_load_audio_file");
        return -1;
    }

    // TODO: Implement audio file loading (WAV/MP3)
    dia_set_error("Audio file loading not yet implemented");
    return -1;
}

int dia_save_audio_file(
    const char* path,
    const float* samples,
    size_t num_samples,
    int32_t sample_rate
) {
    if (!path || !samples) {
        dia_set_error("Invalid arguments to dia_save_audio_file");
        return -1;
    }

    // TODO: Implement audio file saving (WAV)
    dia_set_error("Audio file saving not yet implemented");
    return -1;
}
