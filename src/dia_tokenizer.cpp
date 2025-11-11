/**
 * dia_tokenizer.cpp - Text tokenization implementation
 */

#include "dia_tokenizer.h"
#include <stdlib.h>
#include <string.h>

int dia_tokenize(
    const char* text,
    uint8_t** tokens,
    size_t* num_tokens
) {
    if (!text || !tokens || !num_tokens) {
        return -1;
    }

    // TODO: Implement byte-level tokenization with speaker tag replacement
    // - Scan for [S1] and [S2] tags
    // - Replace with DIA_TOKEN_S1, DIA_TOKEN_S2
    // - Convert rest to UTF-8 bytes

    return -1;
}

int dia_detokenize(
    const uint8_t* tokens,
    size_t num_tokens,
    char** text
) {
    if (!tokens || !text) { 
        return -1;
    }

    // TODO: Implement detokenization
    // - Convert bytes to UTF-8 text
    // - Replace DIA_TOKEN_S1, DIA_TOKEN_S2 with [S1], [S2]

    return -1;
}
