#ifndef GPT2_TOKENIZER_H
#define GPT2_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

struct gpt2_tokenizer {
    char **token_to_str;
    int *str_to_id;
    int vocab_size;
    int merges_cap;
    char **merges;
    int num_merges;
    unsigned char byte_encoder[256];
    unsigned char byte_decoder[256];
};

int gpt2_tokenizer_load(
    struct gpt2_tokenizer *tok,
    const char *vocab_path,
    const char *merges_path
);

void gpt2_tokenizer_free(struct gpt2_tokenizer *tok);

int gpt2_tokenizer_encode(
    const struct gpt2_tokenizer *tok,
    const char *text,
    int32_t *out_ids,
    int max_ids
);

int gpt2_tokenizer_decode(
    const struct gpt2_tokenizer *tok,
    const int32_t *ids,
    int n_ids,
    char *out_text,
    size_t out_cap
);

#endif
