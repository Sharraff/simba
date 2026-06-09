#include <math.h>
#include <stddef.h>
#include <string.h>

#include "../kernels.h"

void attention_scores_fp32_kernel(
    void *scores,
    const void *q,
    const void *k,
    int64_t seq,
    int64_t d_k,
    float scale
)
{
    float *S = (float *)scores;
    const float *Q = (const float *)q;
    const float *K = (const float *)k;

    for (int64_t i = 0; i < seq; i++) {
        for (int64_t j = 0; j < seq; j++) {
            float sum = 0.f;

            for (int64_t p = 0; p < d_k; p++)
                sum += Q[i * d_k + p] * K[j * d_k + p];

            S[i * seq + j] = sum * scale;
        }
    }
}

void causal_mask_fp32_kernel(
    void *scores,
    int64_t seq
)
{
    float *S = (float *)scores;

    for (int64_t i = 0; i < seq; i++) {
        for (int64_t j = i + 1; j < seq; j++)
            S[i * seq + j] = -INFINITY;
    }
}

void attention_weighted_sum_fp32_kernel(
    void *out,
    const void *weights,
    const void *v,
    int64_t seq,
    int64_t d_v
)
{
    matmul_fp32_kernel(out, weights, v, seq, d_v, seq);
}

void attention_output_proj_fp32_kernel(
    void *out,
    const void *context,
    const void *wo,
    int64_t seq,
    int64_t d_v,
    int64_t d_out
)
{
    matmul_fp32_kernel(out, context, wo, seq, d_out, d_v);
}

size_t attention_fp32_workspace_bytes(
    int64_t seq,
    int64_t d_v
)
{
    size_t scores = (size_t)seq * (size_t)seq * sizeof(float);
    size_t context = (size_t)seq * (size_t)d_v * sizeof(float);
    return scores + context;
}

void attention_fp32_kernel(
    void *out,
    const void *q,
    const void *k,
    const void *v,
    const void *wo,
    int64_t seq,
    int64_t d_k,
    int64_t d_v,
    int64_t d_out,
    int causal,
    float scale,
    void *workspace
)
{
    float *scores = (float *)workspace;
    float *context = scores + seq * seq;

    if (scale == 0.f)
        scale = 1.f / sqrtf((float)d_k);

    attention_scores_fp32_kernel(scores, q, k, seq, d_k, scale);

    if (causal)
        causal_mask_fp32_kernel(scores, seq);

    softmax_rows_fp32_kernel(scores, scores, seq, seq);
    attention_weighted_sum_fp32_kernel(context, scores, v, seq, d_v);
    attention_output_proj_fp32_kernel(out, context, wo, seq, d_v, d_out);
}
