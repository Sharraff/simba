#include <math.h>

#include "../kernels.h"

void layernorm_fp32_kernel(
    void *out,
    const void *in,
    const void *gamma,
    const void *beta,
    int64_t outer,
    int64_t norm_len,
    float eps
)
{
    float *O = (float *)out;
    const float *X = (const float *)in;
    const float *G = (const float *)gamma;
    const float *B = (const float *)beta;

    for (int64_t o = 0; o < outer; o++) {
        const float *row = X + o * norm_len;
        float *row_out = O + o * norm_len;

        float mean = 0.f;
        for (int64_t i = 0; i < norm_len; i++)
            mean += row[i];
        mean /= (float)norm_len;

        float var = 0.f;
        for (int64_t i = 0; i < norm_len; i++) {
            float d = row[i] - mean;
            var += d * d;
        }
        var /= (float)norm_len;

        float inv_std = 1.f / sqrtf(var + eps);
        for (int64_t i = 0; i < norm_len; i++)
            row_out[i] = (row[i] - mean) * inv_std * G[i] + B[i];
    }
}
