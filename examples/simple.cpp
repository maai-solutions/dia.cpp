/**
 * simple.cpp - Simple text-to-speech example
 */

#include "dia.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <model.gguf> <text>\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const char* text = argv[2];

    printf("dia.cpp version %s\n\n", dia_version());

    // Load model
    printf("Loading model: %s\n", model_path);
    dia_model_t* model = dia_load_model(model_path);
    if (!model) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        return 1;
    }

    // Generate speech
    printf("Generating speech for: %s\n", text);
    dia_params_t params = dia_default_params();
    float* audio = NULL;
    size_t audio_len = 0;

    if (dia_generate(model, &params, text, NULL, 0, &audio, &audio_len) != 0) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        dia_free_model(model);
        return 1;
    }

    // Save output
    printf("Saving to output.wav\n");
    if (dia_save_audio_file("output.wav", audio, audio_len, 44100) != 0) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        free(audio);
        dia_free_model(model);
        return 1;
    }

    printf("Done! Generated %zu samples\n", audio_len);

    free(audio);
    dia_free_model(model);
    return 0;
}
