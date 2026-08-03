#ifndef GPT2_H
#define GPT2_H

#include <stddef.h>
#include <stdint.h>

#include "../cache/kv_cache.h"
#include "../runtime/tensor_runtime.h"

/* GPT-2 small (124M) defaults */
#define GPT2_VOCAB_SIZE 50257
#define GPT2_N_CTX      1024
#define GPT2_N_EMBD      768
#define GPT2_N_LAYER      12
#define GPT2_N_HEAD       12
#define GPT2_HEAD_DIM     (GPT2_N_EMBD / GPT2_N_HEAD)

struct gpt2_config {
    int vocab_size;
    int n_ctx;
    int n_embd;
    int n_layer;
    int n_head;
    float ln_eps;
};

struct gpt2_layer_weights {
    float *ln1_w;
    float *ln1_b;
    float *attn_w;      /* [n_embd, 3*n_embd] */
    float *attn_b;      /* [3*n_embd] */
    float *attn_proj_w; /* [n_embd, n_embd] */
    float *attn_proj_b;
    float *ln2_w;
    float *ln2_b;
    float *mlp_fc_w;    /* [n_embd, 4*n_embd] */
    float *mlp_fc_b;
    float *mlp_proj_w;  /* [4*n_embd, n_embd] */
    float *mlp_proj_b;
};

struct gpt2_weights {
    float *wte;         /* [vocab, n_embd] */
    float *wpe;         /* [n_ctx, n_embd] */
    float *ln_f_w;
    float *ln_f_b;
    struct gpt2_layer_weights *layers;
    size_t nbytes;
};

struct gpt2_model {
    struct gpt2_config config;
    struct gpt2_weights weights;
    struct context ctx;

    /* Lazy graph: built on first gpt2_build_graph() call */
    int graph_built;
    struct graph *graph;
    struct base_tensor *graph_logits;

    /* Scratch buffers reused across forwards */
    float *scratch;
    size_t scratch_bytes;
};

struct gpt2_config gpt2_config_small(void);

int gpt2_model_init(struct gpt2_model *m, const struct gpt2_config *cfg);

void gpt2_model_free(struct gpt2_model *m);

/*
 * Forward pass with KV cache (eager). Writes logits for last token to logits_out
 * [vocab_size]. token_ids length = n_tokens; cache updated in place.
 */
int gpt2_forward(
    struct gpt2_model *m,
    struct kv_cache *cache,
    const int32_t *token_ids,
    int n_tokens,
    float *logits_out
);

/*
 * Build computation graph lazily from tensor ops (no KV cache).
 * Replays via graph_compute; input token tensor must match built seq length.
 */
int gpt2_build_graph(
    struct gpt2_model *m,
    const int32_t *token_ids,
    int n_tokens
);

int gpt2_run_graph(struct gpt2_model *m);

#endif
