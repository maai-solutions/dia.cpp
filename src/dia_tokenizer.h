/**
 * dia_tokenizer.h - Text tokenization (byte-level encoding, speaker tags)
 */

#ifndef DIA_TOKENIZER_H
#define DIA_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Speaker tag tokens
#define DIA_TOKEN_S1 0x01  // [S1]
#define DIA_TOKEN_S2 0x02  // [S2]
#define DIA_TOKEN_BOS 0x03 // Beginning of sequence
#define DIA_TOKEN_EOS 0x04 // End of sequence

/**
 * Tokenize text to byte sequence
 * Replaces [S1] with 0x01, [S2] with 0x02
 * @param text Input text
 * @param tokens Output token array (allocated by function)
 * @param num_tokens Output number of tokens
 * @return 0 on success, negative on error
 */
int dia_tokenize(
    const char* text,
    uint8_t** tokens,
    size_t* num_tokens
);

/**
 * Detokenize byte sequence to text
 * @param tokens Input token array
 * @param num_tokens Number of tokens
 * @param text Output text (allocated by function)
 * @return 0 on success, negative on error
 */
int dia_detokenize(
    const uint8_t* tokens,
    size_t num_tokens,
    char** text
);

#ifdef __cplusplus
}
#endif

#endif // DIA_TOKENIZER_H
