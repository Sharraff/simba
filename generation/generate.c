#include "generate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
)
{
    if (!model || !tok || !cache || !rng || !prompt || !out_text || out_cap == 0)
        return -1;

    int32_t tokens[2048];
    int n = gpt2_tokenizer_encode(tok, prompt, tokens, 2048);
    if (n <= 0)
        return -1;

    int V = model->config.vocab_size;
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    if (!logits)
        return -1;

    kv_cache_reset(cache);

    if (gpt2_forward(model, cache, tokens, n, logits) != 0) {
        free(logits);
        return -1;
    }

    int total = n;
    int max_total = n + max_new_tokens;
    if (max_total > (int)(sizeof(tokens) / sizeof(tokens[0])))
        max_total = (int)(sizeof(tokens) / sizeof(tokens[0]));

    for (int step = 0; step < max_new_tokens && total < max_total; step++) {
        int next = sampler_sample(logits, V, temperature, top_k, rng);
        tokens[total++] = (int32_t)next;

        if (gpt2_forward(model, cache, &tokens[total - 1], 1, logits) != 0)
            break;
    }

    gpt2_tokenizer_decode(tok, tokens, total, out_text, out_cap);
    free(logits);
    return total;
}
