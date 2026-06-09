#include <math.h>
#include <stdlib.h>

#include "../kernels.h"
#include "../internal/half_bf16_convert.h"

void attention_scores_bf16_kernel(
    void *scores,
    const void *q,
    const void *k,
    int64_t seq,
    int64_t d_k,
    float scale
)
{
    float *buf = (float *)malloc((size_t)seq * (size_t)seq * sizeof(float));
    float *q_f = (float *)malloc((size_t)seq * (size_t)d_k * sizeof(float));
    float *k_f = (float *)malloc((size_t)seq * (size_t)d_k * sizeof(float));

    if (!buf || !q_f || !k_f) {
        free(buf);
        free(q_f);
        free(k_f);
        return;
    }

    const uint16_t *Q = (const uint16_t *)q;
    const uint16_t *K = (const uint16_t *)k;

    for (int64_t i = 0; i < seq * d_k; i++) {
        q_f[i] = bf16_bits_to_f32(Q[i]);
        k_f[i] = bf16_bits_to_f32(K[i]);
    }

    attention_scores_fp32_kernel(buf, q_f, k_f, seq, d_k, scale);

    uint16_t *S = (uint16_t *)scores;
    for (int64_t i = 0; i < seq * seq; i++)
        S[i] = f32_to_bf16_bits(buf[i]);

    free(buf);
    free(q_f);
    free(k_f);
}

void causal_mask_bf16_kernel(
    void *scores,
    int64_t seq
)
{
    float *buf = (float *)malloc((size_t)seq * (size_t)seq * sizeof(float));
    if (!buf)
        return;

    const uint16_t *S = (const uint16_t *)scores;
    for (int64_t i = 0; i < seq * seq; i++)
        buf[i] = bf16_bits_to_f32(S[i]);

    causal_mask_fp32_kernel(buf, seq);

    uint16_t *out = (uint16_t *)scores;
    for (int64_t i = 0; i < seq * seq; i++)
        out[i] = f32_to_bf16_bits(buf[i]);

    free(buf);
}

void attention_bf16_kernel(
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
    (void)workspace;

    float *scores = (float *)malloc((size_t)seq * (size_t)seq * sizeof(float));
    float *context = (float *)malloc((size_t)seq * (size_t)d_v * sizeof(float));
    float *q_f = (float *)malloc((size_t)seq * (size_t)d_k * sizeof(float));
    float *k_f = (float *)malloc((size_t)seq * (size_t)d_k * sizeof(float));
    float *v_f = (float *)malloc((size_t)seq * (size_t)d_v * sizeof(float));
    float *wo_f =
        (float *)malloc((size_t)d_v * (size_t)d_out * sizeof(float));
    float *out_f = (float *)malloc((size_t)seq * (size_t)d_out * sizeof(float));

    if (!scores || !context || !q_f || !k_f || !v_f || !wo_f || !out_f) {
        free(scores);
        free(context);
        free(q_f);
        free(k_f);
        free(v_f);
        free(wo_f);
        free(out_f);
        return;
    }

    const uint16_t *Q = (const uint16_t *)q;
    const uint16_t *K = (const uint16_t *)k;
    const uint16_t *V = (const uint16_t *)v;
    const uint16_t *WO = (const uint16_t *)wo;

    for (int64_t i = 0; i < seq * d_k; i++) {
        q_f[i] = bf16_bits_to_f32(Q[i]);
        k_f[i] = bf16_bits_to_f32(K[i]);
    }
    for (int64_t i = 0; i < seq * d_v; i++)
        v_f[i] = bf16_bits_to_f32(V[i]);
    for (int64_t i = 0; i < d_v * d_out; i++)
        wo_f[i] = bf16_bits_to_f32(WO[i]);

    if (scale == 0.f)
        scale = 1.f / sqrtf((float)d_k);

    attention_scores_fp32_kernel(scores, q_f, k_f, seq, d_k, scale);
    if (causal)
        causal_mask_fp32_kernel(scores, seq);
    softmax_rows_fp32_kernel(scores, scores, seq, seq);
    matmul_fp32_kernel(context, scores, v_f, seq, d_v, seq);
    matmul_fp32_kernel(out_f, context, wo_f, seq, d_out, d_v);

    uint16_t *O = (uint16_t *)out;
    for (int64_t i = 0; i < seq * d_out; i++)
        O[i] = f32_to_bf16_bits(out_f[i]);

    free(scores);
    free(context);
    free(q_f);
    free(k_f);
    free(v_f);
    free(wo_f);
    free(out_f);
}
