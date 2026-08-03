#ifndef GPT2_INTERNAL_H
#define GPT2_INTERNAL_H

#include "gpt2.h"

void gpt2_attention_layer_forward(
    float *out,
    const float *x,
    const struct gpt2_layer_weights *lw,
    struct kv_cache *cache,
    int layer,
    int pos,
    int seq,
    int n_embd,
    int n_head,
    float *buf_ln,
    float *buf_qkv,
    float *buf_q,
    float *buf_k,
    float *buf_v,
    float *buf_attn
);

void gpt2_block_forward(
    float *out,
    const float *x,
    const struct gpt2_layer_weights *lw,
    struct kv_cache *cache,
    int layer,
    int pos,
    int seq,
    const struct gpt2_config *cfg,
    float *bufs,
    size_t buf_stride
);

struct base_tensor *gpt2_block_graph(
    struct context *ctx,
    struct base_tensor *x,
    const struct gpt2_layer_weights *lw,
    const struct gpt2_config *cfg,
    int layer
);

#endif
