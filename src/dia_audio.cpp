/**
 * dia_audio.cpp - Audio utilities implementation
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#include "dia_audio.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

// Delay pattern from DIA paper: [0, 8, 9, 10, 11, 12, 13, 14, 15]
// Each channel is offset by this many timesteps
const int32_t DIA_DELAY_PATTERN[9] = {0, 8, 9, 10, 11, 12, 13, 14, 15};

// Special token for padding delayed positions
#define DIA_PAD_TOKEN -1

/**
 * Apply delay pattern to audio codes
 *
 * Input codes: [time_steps, 9] - aligned codes for all 9 channels
 * Output delayed_codes: [delayed_len, 9] - staggered codes with padding
 *
 * Example for 3 timesteps:
 * Input:
 *   t0: [c0_0, c1_0, c2_0, c3_0, c4_0, c5_0, c6_0, c7_0, c8_0]
 *   t1: [c0_1, c1_1, c2_1, c3_1, c4_1, c5_1, c6_1, c7_1, c8_1]
 *   t2: [c0_2, c1_2, c2_2, c3_2, c4_2, c5_2, c6_2, c7_2, c8_2]
 *
 * Output (with delays [0,8,9,...]):
 *   t0:  [c0_0, PAD,  PAD,  PAD,  PAD,  PAD,  PAD,  PAD,  PAD]
 *   t1:  [c0_1, PAD,  PAD,  PAD,  PAD,  PAD,  PAD,  PAD,  PAD]
 *   ...
 *   t8:  [c0_8, c1_0, PAD,  PAD,  PAD,  PAD,  PAD,  PAD,  PAD]
 *   t9:  [c0_9, c1_1, c2_0, PAD,  PAD,  PAD,  PAD,  PAD,  PAD]
 *   ...
 */
int dia_apply_delay_pattern(
    const int32_t* codes,
    size_t time_steps,
    int32_t** delayed_codes,
    size_t* delayed_len
) {
    if (!codes || !delayed_codes || !delayed_len) {
        return -1;
    }

    // Calculate maximum delay
    int32_t max_delay = 0;
    for (int i = 0; i < 9; i++) {
        if (DIA_DELAY_PATTERN[i] > max_delay) {
            max_delay = DIA_DELAY_PATTERN[i];
        }
    }

    // Output length = input length + max delay
    *delayed_len = time_steps + max_delay;

    // Allocate output buffer
    *delayed_codes = (int32_t*)malloc((*delayed_len) * 9 * sizeof(int32_t));
    if (!*delayed_codes) {
        return -1;
    }

    // Initialize all positions with PAD token
    for (size_t i = 0; i < (*delayed_len) * 9; i++) {
        (*delayed_codes)[i] = DIA_PAD_TOKEN;
    }

    // Apply delay pattern: for each channel, offset by delay amount
    for (int ch = 0; ch < 9; ch++) {
        int32_t delay = DIA_DELAY_PATTERN[ch];

        for (size_t t = 0; t < time_steps; t++) {
            size_t out_pos = t + delay;
            (*delayed_codes)[out_pos * 9 + ch] = codes[t * 9 + ch];
        }
    }

    return 0;
}

/**
 * Revert delay pattern from delayed codes
 *
 * Input delayed_codes: [delayed_len, 9] - staggered codes with padding
 * Output codes: [time_steps, 9] - aligned codes for all 9 channels
 *
 * This removes the padding and aligns all channels back to the original timeline
 */
int dia_revert_delay_pattern(
    const int32_t* delayed_codes,
    size_t delayed_len,
    int32_t** codes,
    size_t* time_steps
) {
    if (!delayed_codes || !codes || !time_steps) {
        return -1;
    }

    // Calculate maximum delay
    int32_t max_delay = 0;
    for (int i = 0; i < 9; i++) {
        if (DIA_DELAY_PATTERN[i] > max_delay) {
            max_delay = DIA_DELAY_PATTERN[i];
        }
    }

    // Output length = input length - max delay
    if (delayed_len <= (size_t)max_delay) {
        return -1;  // Invalid input
    }
    *time_steps = delayed_len - max_delay;

    // Allocate output buffer
    *codes = (int32_t*)malloc((*time_steps) * 9 * sizeof(int32_t));
    if (!*codes) {
        return -1;
    }

    // Revert delay pattern: for each channel, remove the offset
    for (int ch = 0; ch < 9; ch++) {
        int32_t delay = DIA_DELAY_PATTERN[ch];

        for (size_t t = 0; t < *time_steps; t++) {
            size_t in_pos = t + delay;
            if (in_pos < delayed_len) {
                (*codes)[t * 9 + ch] = delayed_codes[in_pos * 9 + ch];
            } else {
                // Shouldn't happen with correct input
                (*codes)[t * 9 + ch] = DIA_PAD_TOKEN;
            }
        }
    }

    return 0;
}

/**
 * Simple linear interpolation resampling
 *
 * For more advanced resampling, consider using libsamplerate or similar
 */
int dia_resample_audio(
    const float* input,
    size_t input_len,
    int32_t input_rate,
    float** output,
    size_t* output_len,
    int32_t output_rate
) {
    if (!input || !output || !output_len) {
        return -1;
    }

    if (input_rate <= 0 || output_rate <= 0) {
        return -1;
    }

    // Calculate output length
    *output_len = (size_t)((double)input_len * output_rate / input_rate);

    // Allocate output buffer
    *output = (float*)malloc(*output_len * sizeof(float));
    if (!*output) {
        return -1;
    }

    // Resampling ratio
    double ratio = (double)input_rate / output_rate;

    // Linear interpolation
    for (size_t i = 0; i < *output_len; i++) {
        double src_pos = i * ratio;
        size_t src_idx = (size_t)src_pos;
        double frac = src_pos - src_idx;

        if (src_idx + 1 < input_len) {
            // Interpolate between two samples
            (*output)[i] = (float)((1.0 - frac) * input[src_idx] + frac * input[src_idx + 1]);
        } else if (src_idx < input_len) {
            // Last sample, no interpolation
            (*output)[i] = input[src_idx];
        } else {
            // Beyond input, pad with zeros
            (*output)[i] = 0.0f;
        }
    }

    return 0;
}

/**
 * Get the effective timestep for a channel given the delay pattern
 */
int32_t dia_get_channel_timestep(int32_t delayed_timestep, int32_t channel) {
    if (channel < 0 || channel >= 9) {
        return -1;
    }

    int32_t delay = DIA_DELAY_PATTERN[channel];
    int32_t effective_timestep = delayed_timestep - delay;

    return effective_timestep >= 0 ? effective_timestep : -1;
}

/**
 * Check if a position in the delayed sequence is valid (not padding)
 */
bool dia_is_valid_position(int32_t delayed_timestep, int32_t channel) {
    return dia_get_channel_timestep(delayed_timestep, channel) >= 0;
}
