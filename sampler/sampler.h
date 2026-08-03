#ifndef SAMPLER_H
#define SAMPLER_H

#include <stdint.h>

typedef struct {
    uint32_t state;
} sampler_rng;

void sampler_rng_seed(sampler_rng *rng, uint32_t seed);

int sampler_sample(
    const float *logits,
    int vocab_size,
    float temperature,
    int top_k,
    sampler_rng *rng
);

#endif
