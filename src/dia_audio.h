/**
 * dia_audio.h - Audio utilities (delay patterns, resampling)
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */

#ifndef DIA_AUDIO_H
#define DIA_AUDIO_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Delay pattern for 9-channel audio codes [0, 8, 9, 10, 11, 12, 13, 14, 15]
extern const int32_t DIA_DELAY_PATTERN[9];

/**
 * Apply delay pattern to audio codes
 * Offsets each channel by its delay value
 * @param codes Input codes [time, 9]
 * @param time_steps Number of time steps
 * @param delayed_codes Output delayed codes (allocated by function)
 * @param delayed_len Output length
 * @return 0 on success, negative on error
 */
int dia_apply_delay_pattern(
    const int32_t* codes,
    size_t time_steps,
    int32_t** delayed_codes,
    size_t* delayed_len
);

/**
 * Revert delay pattern from audio codes
 * Undoes the delay offsets
 * @param delayed_codes Input delayed codes
 * @param delayed_len Length of delayed codes
 * @param codes Output original codes (allocated by function)
 * @param time_steps Output number of time steps
 * @return 0 on success, negative on error
 */
int dia_revert_delay_pattern(
    const int32_t* delayed_codes,
    size_t delayed_len,
    int32_t** codes,
    size_t* time_steps
);

/**
 * Resample audio from one sample rate to another
 * @param input Input samples
 * @param input_len Input length
 * @param input_rate Input sample rate
 * @param output Output samples (allocated by function)
 * @param output_len Output length
 * @param output_rate Target sample rate
 * @return 0 on success, negative on error
 */
int dia_resample_audio(
    const float* input,
    size_t input_len,
    int32_t input_rate,
    float** output,
    size_t* output_len,
    int32_t output_rate
);

/**
 * Get the effective timestep for a channel given the delay pattern
 * @param delayed_timestep Position in delayed sequence
 * @param channel Channel index (0-8)
 * @return Effective timestep, or -1 if position is padding
 */
int32_t dia_get_channel_timestep(int32_t delayed_timestep, int32_t channel);

/**
 * Check if a position in the delayed sequence is valid (not padding)
 * @param delayed_timestep Position in delayed sequence
 * @param channel Channel index (0-8)
 * @return true if valid, false if padding
 */
bool dia_is_valid_position(int32_t delayed_timestep, int32_t channel);

#ifdef __cplusplus
}
#endif

#endif // DIA_AUDIO_H
