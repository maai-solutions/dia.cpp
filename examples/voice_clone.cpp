/**
 * voice_clone.cpp - Voice cloning example
 */

#include "dia.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc < 4) {
        printf("Usage: %s <model.gguf> <voice_prompt.wav> <text>\n", argv[0]);
        printf("\nExample:\n");
        printf("  %s model.gguf voice.wav \"[S1] This will sound like the voice prompt.\"\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const char* prompt_path = argv[2];
    const char* text = argv[3];

    printf("dia.cpp version %s\n\n", dia_version());

    // Load model
    printf("Loading model: %s\n", model_path);
    dia_model_t* model = dia_load_model(model_path);
    if (!model) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        return 1;
    }

    // Load voice prompt
    printf("Loading voice prompt: %s\n", prompt_path);
    float* prompt_audio = NULL;
    size_t prompt_len = 0;
    int32_t prompt_rate = 0;

    if (dia_load_audio_file(prompt_path, &prompt_audio, &prompt_len, &prompt_rate) != 0) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        dia_free_model(model);
        return 1;
    }

    printf("Loaded %zu samples at %d Hz\n", prompt_len, prompt_rate);

    // Generate speech with voice cloning
    printf("Generating speech for: %s\n", text);
    dia_params_t params = dia_default_params();
    params.use_audio_prompt = true;

    float* audio = NULL;
    size_t audio_len = 0;

    if (dia_generate(model, &params, text, prompt_audio, prompt_len, &audio, &audio_len) != 0) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        free(prompt_audio);
        dia_free_model(model);
        return 1;
    }

    // Save output
    printf("Saving to cloned_voice.wav\n");
    if (dia_save_audio_file("cloned_voice.wav", audio, audio_len, 44100) != 0) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        free(audio);
        free(prompt_audio);
        dia_free_model(model);
        return 1;
    }

    printf("Done! Generated %zu samples\n", audio_len);

    free(audio);
    free(prompt_audio);
    dia_free_model(model);
    return 0;
}
