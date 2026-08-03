#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../cache/kv_cache.h"
#include "../generation/generate.h"
#include "../loader/gpt2_bin.h"
#include "../models/gpt2.h"
#include "../sampler/sampler.h"
#include "../tokenizer/gpt2_tokenizer.h"

int main(int argc, char **argv)
{
    const char *weights = "weights/gpt2_124m.bin";
    const char *vocab = "tokenizer/vocab.json";
    const char *merges = "tokenizer/merges.txt";
    const char *prompt = "Hello";
    int max_tokens = 32;
    float temperature = 0.8f;
    int top_k = 40;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc)
            weights = argv[++i];
        else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc)
            vocab = argv[++i];
        else if (strcmp(argv[i], "--merges") == 0 && i + 1 < argc)
            merges = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)
            prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc)
            max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc)
            temperature = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc)
            top_k = atoi(argv[++i]);
    }

    struct gpt2_model model = {0};
    struct gpt2_tokenizer tok = {0};

    if (gpt2_load_weights_bin(&model, weights) != 0) {
        fprintf(
            stderr,
            "Failed to load weights from %s\n"
            "Run: python scripts/convert_gpt2_to_bin.py\n",
            weights
        );
        return 1;
    }

    if (gpt2_tokenizer_load(&tok, vocab, merges) != 0) {
        fprintf(stderr, "Failed to load tokenizer from %s / %s\n", vocab, merges);
        gpt2_model_free(&model);
        return 1;
    }

    struct kv_cache *cache = kv_cache_create(
        model.config.n_layer,
        model.config.n_embd,
        model.config.n_ctx
    );
    if (!cache) {
        gpt2_tokenizer_free(&tok);
        gpt2_model_free(&model);
        return 1;
    }

    sampler_rng rng;
    sampler_rng_seed(&rng, 42u);

    char out[4096];
    int n = gpt2_generate(
        &model,
        &tok,
        cache,
        &rng,
        prompt,
        max_tokens,
        temperature,
        top_k,
        out,
        sizeof(out)
    );

    if (n < 0) {
        fprintf(stderr, "Generation failed\n");
    } else {
        printf("Prompt: %s\n", prompt);
        printf("Output: %s\n", out);
    }

    if (gpt2_build_graph(&model, (const int32_t[]){0, 1}, 2) == 0 &&
        model.graph) {
        printf("Lazy graph built with %d nodes\n", model.graph->num_nodes);
    }

    kv_cache_free(cache);
    gpt2_tokenizer_free(&tok);
    gpt2_model_free(&model);
    return n < 0 ? 1 : 0;
}
