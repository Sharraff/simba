#ifndef KV_CACHE_H
#define KV_CACHE_H

#include <stdint.h>

/*
 * Per-layer KV cache for autoregressive attention.
 * Layout: k/v [max_seq, n_embd] row-major per layer.
 */
struct kv_cache {
    int n_layers;
    int n_embd;
    int max_seq;
    int len;

    float **k;
    float **v;
};

struct kv_cache *kv_cache_create(int n_layers, int n_embd, int max_seq);

void kv_cache_reset(struct kv_cache *cache);

void kv_cache_free(struct kv_cache *cache);

/*
 * Write key/value rows for positions [pos, pos+seq) from src [seq, n_embd].
 */
void kv_cache_write_layer(
    struct kv_cache *cache,
    int layer,
    int pos,
    const float *k_src,
    const float *v_src,
    int seq
);

const float *kv_cache_k_layer(const struct kv_cache *cache, int layer);

const float *kv_cache_v_layer(const struct kv_cache *cache, int layer);

#endif
