#include "gpt2.h"

#include <math.h>
#include <string.h>

#include "../kernels/kernels.h"

static void split_qkv(
    float *q,
    float *k,
    float *v,
    const float *qkv,
    int seq,
    int n_embd
)
{
    int c = n_embd;

    for (int t = 0; t < seq; t++) {
        memcpy(q + t * c, qkv + t * (3 * c), (size_t)c * sizeof(float));
        memcpy(k + t * c, qkv + t * (3 * c) + c, (size_t)c * sizeof(float));
        memcpy(v + t * c, qkv + t * (3 * c) + 2 * c, (size_t)c * sizeof(float));
    }
}

static void gpt2_mha_forward(
    float *out,
    const float *q,
    const float *k_all,
    const float *v_all,
    const float *proj_w,
    const float *proj_b,
    int q_seq,
    int kv_len,
    int n_embd,
    int n_head,
    int head_dim,
    int causal,
    int q_offset
)
{
    float scale = 1.f / sqrtf((float)head_dim);
    float *scores = (float *)malloc((size_t)q_seq * (size_t)kv_len * sizeof(float));
    float *ctx = (float *)malloc((size_t)q_seq * (size_t)n_embd * sizeof(float));
    float *attn_out = (float *)malloc((size_t)q_seq * (size_t)n_embd * sizeof(float));

    if (!scores || !ctx || !attn_out) {
        free(scores);
        free(ctx);
        free(attn_out);
        return;
    }

    for (int i = 0; i < q_seq; i++) {
        int qi = q_offset + i;

        for (int j = 0; j < kv_len; j++) {
            float s = 0.f;

            for (int h = 0; h < n_head; h++) {
                const float *qh = q + i * n_embd + h * head_dim;
                const float *kh = k_all + j * n_embd + h * head_dim;

                for (int d = 0; d < head_dim; d++)
                    s += qh[d] * kh[d];
            }

            scores[i * kv_len + j] = s * scale;
        }

        if (causal) {
            for (int j = qi + 1; j < kv_len; j++)
                scores[i * kv_len + j] = -INFINITY;
        }
    }

    for (int i = 0; i < q_seq; i++) {
        float *row = scores + i * kv_len;
        float m = row[0];

        for (int j = 1; j < kv_len; j++)
            m = fmaxf(m, row[j]);

        float s = 0.f;
        for (int j = 0; j < kv_len; j++) {
            row[j] = expf(fminf(fmaxf(row[j] - m, -80.f), 80.f));
            s += row[j];
        }
        if (s > 0.f) {
            for (int j = 0; j < kv_len; j++)
                row[j] /= s;
        }
    }

    memset(ctx, 0, (size_t)q_seq * (size_t)n_embd * sizeof(float));
    for (int i = 0; i < q_seq; i++) {
        const float *wrow = scores + i * kv_len;

        for (int j = 0; j < kv_len; j++) {
            float w = wrow[j];
            const float *vrow = v_all + j * n_embd;

            for (int d = 0; d < n_embd; d++)
                ctx[i * n_embd + d] += w * vrow[d];
        }
    }

    matmul_fp32_kernel(attn_out, ctx, proj_w, q_seq, n_embd, n_embd);
    add_bias_rows_fp32_kernel(out, attn_out, proj_b, q_seq, n_embd);

    free(scores);
    free(ctx);
    free(attn_out);
}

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
)
{
    int head_dim = n_embd / n_head;
    int kv_len = pos + seq;

    layernorm_fp32_kernel(
        buf_ln,
        x,
        lw->ln1_w,
        lw->ln1_b,
        seq,
        n_embd,
        1e-5f
    );

    matmul_fp32_kernel(buf_qkv, buf_ln, lw->attn_w, seq, 3 * n_embd, n_embd);
    add_bias_rows_fp32_kernel(buf_qkv, buf_qkv, lw->attn_b, seq, 3 * n_embd);

    split_qkv(buf_q, buf_k, buf_v, buf_qkv, seq, n_embd);
    kv_cache_write_layer(cache, layer, pos, buf_k, buf_v, seq);

    gpt2_mha_forward(
        buf_attn,
        buf_q,
        kv_cache_k_layer(cache, layer),
        kv_cache_v_layer(cache, layer),
        lw->attn_proj_w,
        lw->attn_proj_b,
        seq,
        kv_len,
        n_embd,
        n_head,
        head_dim,
        1,
        pos
    );

    for (int i = 0; i < seq * n_embd; i++)
        out[i] = x[i] + buf_attn[i];
}
