#ifndef GENERATE_H
#define GENERATE_H

#include <stddef.h>

#include "../cache/kv_cache.h"
#include "../models/gpt2.h"
#include "../sampler/sampler.h"
#include "../tokenizer/gpt2_tokenizer.h"

int gpt2_generate(
    struct gpt2_model *model,
    struct gpt2_tokenizer *tok,
    struct kv_cache *cache,
    sampler_rng *rng,
    const char *prompt,
    int max_new_tokens,
    float temperature,
    int top_k,
    char *out_text,
    size_t out_cap
);

#endif
