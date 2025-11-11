/**
 * benchmark.cpp - Performance benchmarking tool
 */

#include "dia.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1000000.0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];

    printf("=== dia.cpp Performance Benchmark ===\n");
    printf("Version: %s\n\n", dia_version());

    // Load model
    printf("Loading model: %s\n", model_path);
    double start = get_time_ms();
    dia_model_t* model = dia_load_model(model_path);
    if (!model) {
        fprintf(stderr, "Error: %s\n", dia_get_error());
        return 1;
    }
    double load_time = get_time_ms() - start;
    printf("Model loaded in %.2f ms\n\n", load_time);

    // Test cases
    const char* test_texts[] = {
        "[S1] Hello, world!",
        "[S1] This is a short test. [S2] Yes, it is.",
        "[S1] The quick brown fox jumps over the lazy dog. [S2] That's a pangram!",
        "[S1] (laughs) That's hilarious! [S2] I know, right? (chuckles)"
    };
    int n_tests = sizeof(test_texts) / sizeof(test_texts[0]);

    dia_params_t params = dia_default_params();
    params.verbose = false;

    double total_time = 0.0;
    size_t total_samples = 0;

    for (int i = 0; i < n_tests; i++) {
        printf("Test %d/%d: %s\n", i + 1, n_tests, test_texts[i]);

        float* audio = NULL;
        size_t audio_len = 0;

        start = get_time_ms();
        int ret = dia_generate(model, &params, test_texts[i], NULL, 0, &audio, &audio_len);
        double gen_time = get_time_ms() - start;

        if (ret != 0) {
            fprintf(stderr, "Error: %s\n", dia_get_error());
            continue;
        }

        double audio_duration = (double)audio_len / 44100.0;
        double rtf = gen_time / 1000.0 / audio_duration;

        printf("  Generated: %zu samples (%.2f sec)\n", audio_len, audio_duration);
        printf("  Time: %.2f ms\n", gen_time);
        printf("  RTF: %.2fx\n\n", rtf);

        total_time += gen_time;
        total_samples += audio_len;

        free(audio);
    }

    // Summary
    printf("=== Summary ===\n");
    printf("Total tests: %d\n", n_tests);
    printf("Total generation time: %.2f ms\n", total_time);
    printf("Total audio generated: %.2f sec\n", (double)total_samples / 44100.0);
    printf("Average time per test: %.2f ms\n", total_time / n_tests);
    printf("Overall RTF: %.2fx\n", total_time / 1000.0 / ((double)total_samples / 44100.0));

    dia_free_model(model);
    return 0;
}
