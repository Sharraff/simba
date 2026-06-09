#include <math.h>

#include "../kernels.h"
#include "../internal/half_bf16_convert.h"

void layernorm_bf16_kernel(
    void *out,
    const void *in,
    const void *gamma,
    const void *beta,
    int64_t outer,
    int64_t norm_len,
    float eps
)
{
    uint16_t *O = (uint16_t *)out;
    const uint16_t *X = (const uint16_t *)in;
    const uint16_t *G = (const uint16_t *)gamma;
    const uint16_t *B = (const uint16_t *)beta;

    for (int64_t o = 0; o < outer; o++) {
        float mean = 0.f;

        for (int64_t i = 0; i < norm_len; i++)
            mean += bf16_bits_to_f32(X[o * norm_len + i]);
        mean /= (float)norm_len;

        float var = 0.f;
        for (int64_t i = 0; i < norm_len; i++) {
            float d = bf16_bits_to_f32(X[o * norm_len + i]) - mean;
            var += d * d;
        }
        var /= (float)norm_len;

        float inv_std = 1.f / sqrtf(var + eps);
        for (int64_t i = 0; i < norm_len; i++) {
            float x = bf16_bits_to_f32(X[o * norm_len + i]);
            float g = bf16_bits_to_f32(G[i]);
            float b = bf16_bits_to_f32(B[i]);
            O[o * norm_len + i] =
                f32_to_bf16_bits((x - mean) * inv_std * g + b);
        }
    }
}
