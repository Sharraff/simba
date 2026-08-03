#include "sampler.h"

#include <math.h>
#include <stdlib.h>

static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

void sampler_rng_seed(sampler_rng *rng, uint32_t seed)
{
    if (!rng)
        return;
    rng->state = seed ? seed : 0x12345678u;
}

int sampler_sample(
    const float *logits,
    int vocab_size,
    float temperature,
    int top_k,
    sampler_rng *rng
)
{
    if (!logits || vocab_size <= 0 || !rng)
        return 0;

    float *probs = (float *)malloc((size_t)vocab_size * sizeof(float));
    int *indices = (int *)malloc((size_t)vocab_size * sizeof(int));
    if (!probs || !indices) {
        free(probs);
        free(indices);
        return 0;
    }

    float maxv = logits[0];
    for (int i = 1; i < vocab_size; i++)
        maxv = fmaxf(maxv, logits[i]);

    float sum = 0.f;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i] - maxv;
        if (temperature > 0.f)
            v /= temperature;
        probs[i] = expf(fminf(fmaxf(v, -80.f), 80.f));
        sum += probs[i];
        indices[i] = i;
    }

    if (sum > 0.f) {
        for (int i = 0; i < vocab_size; i++)
            probs[i] /= sum;
    }

    if (top_k > 0 && top_k < vocab_size) {
        for (int i = 0; i < top_k; i++) {
            int best = i;
            for (int j = i + 1; j < vocab_size; j++) {
                if (probs[j] > probs[best])
                    best = j;
            }
            float tp = probs[i];
            int ti = indices[i];
            probs[i] = probs[best];
            indices[i] = indices[best];
            probs[best] = tp;
            indices[best] = ti;
        }
        sum = 0.f;
        for (int i = 0; i < top_k; i++)
            sum += probs[i];
        for (int i = 0; i < top_k; i++)
            probs[i] /= sum > 0.f ? sum : 1.f;

        float r = (float)xorshift32(&rng->state) / 4294967296.f;
        float c = 0.f;
        for (int i = 0; i < top_k; i++) {
            c += probs[i];
            if (r <= c) {
                int out = indices[i];
                free(probs);
                free(indices);
                return out;
            }
        }
        int out = indices[top_k - 1];
        free(probs);
        free(indices);
        return out;
    }

    float r = (float)xorshift32(&rng->state) / 4294967296.f;
    float c = 0.f;
    for (int i = 0; i < vocab_size; i++) {
        c += probs[i];
        if (r <= c) {
            free(probs);
            free(indices);
            return i;
        }
    }

    free(probs);
    free(indices);
    return vocab_size - 1;
}
