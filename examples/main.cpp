/**
 * main.cpp - Main CLI tool for dia.cpp
 */

#include "dia.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>

static void print_usage(const char* program) {
    printf("Usage: %s [options]\n\n", program);
    printf("Options:\n");
    printf("  -m, --model PATH          Path to model file (required)\n");
    printf("  -t, --text TEXT           Input text with speaker tags\n");
    printf("  -o, --output PATH         Output audio file (default: output.wav)\n");
    printf("  -p, --prompt PATH         Audio prompt for voice cloning\n");
    printf("  -T, --temperature FLOAT   Sampling temperature (default: 1.0)\n");
    printf("  -k, --top-k INT          Top-k sampling (default: 50)\n");
    printf("  -P, --top-p FLOAT        Top-p sampling (default: 0.95)\n");
    printf("  -c, --cfg-scale FLOAT    CFG scale (default: 3.0)\n");
    printf("  -s, --seed INT           Random seed (default: -1)\n");
    printf("  -v, --verbose            Verbose output\n");
    printf("  -h, --help               Show this help message\n");
    printf("\n");
    printf("Examples:\n");
    printf("  %s -m model.gguf -t \"[S1] Hello world!\"\n", program);
    printf("  %s -m model.gguf -t \"[S1] Hi! [S2] How are you?\" -o dialogue.wav\n", program);
    printf("  %s -m model.gguf -t \"[S1] Test\" -p voice.wav -o cloned.wav\n", program);
}

int main(int argc, char** argv) {
    const char* model_path = NULL;
    const char* text = NULL;
    const char* output_path = "output.wav";
    const char* prompt_path = NULL;

    dia_params_t params = dia_default_params();

    // Parse command line arguments
    static struct option long_options[] = {
        {"model", required_argument, 0, 'm'},
        {"text", required_argument, 0, 't'},
        {"output", required_argument, 0, 'o'},
        {"prompt", required_argument, 0, 'p'},
        {"temperature", required_argument, 0, 'T'},
        {"top-k", required_argument, 0, 'k'},
        {"top-p", required_argument, 0, 'P'},
        {"cfg-scale", required_argument, 0, 'c'},
        {"seed", required_argument, 0, 's'},
        {"verbose", no_argument, 0, 'v'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    int option_index = 0;
    while ((opt = getopt_long(argc, argv, "m:t:o:p:T:k:P:c:s:vh", long_options, &option_index)) != -1) {
        switch (opt) {
            case 'm':
                model_path = optarg;
                break;
            case 't':
                text = optarg;
                break;
            case 'o':
                output_path = optarg;
                break;
            case 'p':
                prompt_path = optarg;
                params.use_audio_prompt = true;
                break;
            case 'T':
                params.temperature = atof(optarg);
                break;
            case 'k':
                params.top_k = atoi(optarg);
                break;
            case 'P':
                params.top_p = atof(optarg);
                break;
            case 'c':
                params.cfg_scale = atof(optarg);
                break;
            case 's':
                params.seed = atoi(optarg);
                break;
            case 'v':
                params.verbose = true;
                break;
            case 'h':
                print_usage(argv[0]);
                return 0;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    // Validate required arguments
    if (!model_path || !text) {
        fprintf(stderr, "Error: --model and --text are required\n\n");
        print_usage(argv[0]);
        return 1;
    }

    // Print configuration
    printf("dia.cpp version %s\n", dia_version());
    printf("Model: %s\n", model_path);
    printf("Text: %s\n", text);
    printf("Output: %s\n", output_path);
    if (prompt_path) {
        printf("Audio prompt: %s\n", prompt_path);
    }
    printf("\n");

    // Load model
    printf("Loading model...\n");
    dia_model_t* model = dia_load_model(model_path);
    if (!model) {
        fprintf(stderr, "Error loading model: %s\n", dia_get_error());
        return 1;
    }
    printf("Model loaded successfully\n\n");

    // Load audio prompt if specified
    float* prompt_audio = NULL;
    size_t prompt_len = 0;
    int32_t prompt_rate = 0;

    if (prompt_path) {
        printf("Loading audio prompt...\n");
        if (dia_load_audio_file(prompt_path, &prompt_audio, &prompt_len, &prompt_rate) != 0) {
            fprintf(stderr, "Error loading audio prompt: %s\n", dia_get_error());
            dia_free_model(model);
            return 1;
        }
        printf("Audio prompt loaded: %zu samples at %d Hz\n\n", prompt_len, prompt_rate);
    }

    // Generate audio
    printf("Generating audio...\n");
    float* output_audio = NULL;
    size_t output_len = 0;

    if (dia_generate(model, &params, text, prompt_audio, prompt_len, &output_audio, &output_len) != 0) {
        fprintf(stderr, "Error generating audio: %s\n", dia_get_error());
        if (prompt_audio) free(prompt_audio);
        dia_free_model(model);
        return 1;
    }

    printf("Generated %zu samples\n\n", output_len);

    // Save output
    printf("Saving audio to %s...\n", output_path);
    if (dia_save_audio_file(output_path, output_audio, output_len, 44100) != 0) {
        fprintf(stderr, "Error saving audio: %s\n", dia_get_error());
        free(output_audio);
        if (prompt_audio) free(prompt_audio);
        dia_free_model(model);
        return 1;
    }

    printf("Done!\n");

    // Cleanup
    free(output_audio);
    if (prompt_audio) free(prompt_audio);
    dia_free_model(model);

    return 0;
}
