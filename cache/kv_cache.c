#include "kv_cache.h"

#include <stdlib.h>
#include <string.h>

struct kv_cache *kv_cache_create(int n_layers, int n_embd, int max_seq)
{
    if (n_layers <= 0 || n_embd <= 0 || max_seq <= 0)
        return NULL;

    struct kv_cache *c = calloc(1, sizeof(*c));
    if (!c)
        return NULL;

    c->n_layers = n_layers;
    c->n_embd = n_embd;
    c->max_seq = max_seq;
    c->len = 0;

    c->k = calloc((size_t)n_layers, sizeof(float *));
    c->v = calloc((size_t)n_layers, sizeof(float *));
    if (!c->k || !c->v) {
        kv_cache_free(c);
        return NULL;
    }

    size_t layer_bytes = (size_t)max_seq * (size_t)n_embd * sizeof(float);
    for (int i = 0; i < n_layers; i++) {
        c->k[i] = malloc(layer_bytes);
        c->v[i] = malloc(layer_bytes);
        if (!c->k[i] || !c->v[i]) {
            kv_cache_free(c);
            return NULL;
        }
    }

    return c;
}

void kv_cache_reset(struct kv_cache *cache)
{
    if (!cache)
        return;
    cache->len = 0;
}

void kv_cache_free(struct kv_cache *cache)
{
    if (!cache)
        return;

    if (cache->k) {
        for (int i = 0; i < cache->n_layers; i++)
            free(cache->k[i]);
        free(cache->k);
    }
    if (cache->v) {
        for (int i = 0; i < cache->n_layers; i++)
            free(cache->v[i]);
        free(cache->v);
    }
    free(cache);
}

void kv_cache_write_layer(
    struct kv_cache *cache,
    int layer,
    int pos,
    const float *k_src,
    const float *v_src,
    int seq
)
{
    if (!cache || !k_src || !v_src || layer < 0 || layer >= cache->n_layers)
        return;
    if (pos < 0 || seq <= 0 || pos + seq > cache->max_seq)
        return;

    size_t row_bytes = (size_t)cache->n_embd * sizeof(float);
    for (int t = 0; t < seq; t++) {
        memcpy(
            cache->k[layer] + ((size_t)pos + (size_t)t) * (size_t)cache->n_embd,
            k_src + (size_t)t * (size_t)cache->n_embd,
            row_bytes
        );
        memcpy(
            cache->v[layer] + ((size_t)pos + (size_t)t) * (size_t)cache->n_embd,
            v_src + (size_t)t * (size_t)cache->n_embd,
            row_bytes
        );
    }

    if (pos + seq > cache->len)
        cache->len = pos + seq;
}

const float *kv_cache_k_layer(const struct kv_cache *cache, int layer)
{
    if (!cache || layer < 0 || layer >= cache->n_layers)
        return NULL;
    return cache->k[layer];
}

const float *kv_cache_v_layer(const struct kv_cache *cache, int layer)
{
    if (!cache || layer < 0 || layer >= cache->n_layers)
        return NULL;
    return cache->v[layer];
}
