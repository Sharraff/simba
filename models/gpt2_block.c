#include "gpt2_internal.h"

#include <math.h>
#include <string.h>

#include "../kernels/kernels.h"
#include "../operators/opps.h"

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
)
{
    int C = cfg->n_embd;
    float *buf_ln = bufs + 0 * buf_stride;
    float *buf_qkv = bufs + 1 * buf_stride;
    float *buf_q = bufs + 2 * buf_stride;
    float *buf_k = bufs + 3 * buf_stride;
    float *buf_v = bufs + 4 * buf_stride;
    float *buf_attn = bufs + 5 * buf_stride;
    float *buf_res1 = bufs + 6 * buf_stride;
    float *buf_ln2 = bufs + 7 * buf_stride;
    float *buf_mlp = bufs + 8 * buf_stride;
    float *buf_mlp2 = bufs + 9 * buf_stride;

    gpt2_attention_layer_forward(
        buf_res1,
        x,
        lw,
        cache,
        layer,
        pos,
        seq,
        C,
        cfg->n_head,
        buf_ln,
        buf_qkv,
        buf_q,
        buf_k,
        buf_v,
        buf_attn
    );

    layernorm_fp32_kernel(
        buf_ln2,
        buf_res1,
        lw->ln2_w,
        lw->ln2_b,
        seq,
        C,
        cfg->ln_eps
    );

    matmul_fp32_kernel(buf_mlp, buf_ln2, lw->mlp_fc_w, seq, 4 * C, C);
    add_bias_rows_fp32_kernel(buf_mlp, buf_mlp, lw->mlp_fc_b, seq, 4 * C);
    gelu_fp32_kernel(buf_mlp2, buf_mlp, (int64_t)seq * 4 * C);
    matmul_fp32_kernel(buf_mlp, buf_mlp2, lw->mlp_proj_w, seq, C, 4 * C);
    add_bias_rows_fp32_kernel(buf_mlp, buf_mlp, lw->mlp_proj_b, seq, C);

    for (int i = 0; i < seq * C; i++)
        out[i] = buf_res1[i] + buf_mlp[i];
}

static struct base_tensor *tensor_linear(
    struct context *ctx,
    struct base_tensor *x,
    struct base_tensor *w,
    struct base_tensor *b
)
{
    struct base_tensor *y = tensor_matmul(ctx, x, w);
    if (!y || !b)
        return y;

    int64_t rows = y->shape[0];
    int64_t cols = y->shape[1];
    float *dst = (float *)y->data;
    const float *bias = (const float *)b->data;

    add_bias_rows_fp32_kernel(dst, dst, bias, rows, cols);
    return y;
}

struct base_tensor *gpt2_block_graph(
    struct context *ctx,
    struct base_tensor *x,
    const struct gpt2_layer_weights *lw,
    const struct gpt2_config *cfg,
    int layer
)
{
    (void)layer;

    int64_t C = cfg->n_embd;
    int64_t dim_c[1] = { C };
    int64_t dim_3c[1] = { 3 * C };
    int64_t dim_4c[1] = { 4 * C };
    int64_t dim_wq[2] = { C, 3 * C };
    int64_t dim_wp[2] = { C, C };
    int64_t dim_fc[2] = { C, 4 * C };
    int64_t dim_fc2[2] = { 4 * C, C };

    struct base_tensor *ln1_w = tensor_wrap_buffer(lw->ln1_w, TYPE_FP32, dim_c, 1);
    struct base_tensor *ln1_b = tensor_wrap_buffer(lw->ln1_b, TYPE_FP32, dim_c, 1);
    struct base_tensor *attn_w = tensor_wrap_buffer(lw->attn_w, TYPE_FP32, dim_wq, 2);
    struct base_tensor *attn_b = tensor_wrap_buffer(lw->attn_b, TYPE_FP32, dim_3c, 1);
    struct base_tensor *attn_pw = tensor_wrap_buffer(lw->attn_proj_w, TYPE_FP32, dim_wp, 2);
    struct base_tensor *attn_pb = tensor_wrap_buffer(lw->attn_proj_b, TYPE_FP32, dim_c, 1);
    struct base_tensor *ln2_w = tensor_wrap_buffer(lw->ln2_w, TYPE_FP32, dim_c, 1);
    struct base_tensor *ln2_b = tensor_wrap_buffer(lw->ln2_b, TYPE_FP32, dim_c, 1);
    struct base_tensor *fc_w = tensor_wrap_buffer(lw->mlp_fc_w, TYPE_FP32, dim_fc, 2);
    struct base_tensor *fc_b = tensor_wrap_buffer(lw->mlp_fc_b, TYPE_FP32, dim_4c, 1);
    struct base_tensor *fc_pw = tensor_wrap_buffer(lw->mlp_proj_w, TYPE_FP32, dim_fc2, 2);
    struct base_tensor *fc_pb = tensor_wrap_buffer(lw->mlp_proj_b, TYPE_FP32, dim_c, 1);

    struct base_tensor *ln1 = tensor_layernorm(ctx, x, ln1_w, ln1_b, cfg->ln_eps);
    struct base_tensor *qkv = tensor_linear(ctx, ln1, attn_w, attn_b);

    int64_t seq = qkv->shape[0];
    int64_t sh_q[2] = { seq, C };

    struct base_tensor *Q = create_tensor(ctx, TYPE_FP32, sh_q, 2);
    struct base_tensor *K = create_tensor(ctx, TYPE_FP32, sh_q, 2);
    struct base_tensor *V = create_tensor(ctx, TYPE_FP32, sh_q, 2);
    const float *qkv_f = (const float *)qkv->data;
    float *qf = (float *)Q->data;
    float *kf = (float *)K->data;
    float *vf = (float *)V->data;

    for (int64_t r = 0; r < seq; r++) {
        memcpy(qf + r * C, qkv_f + r * (3 * C), (size_t)C * sizeof(float));
        memcpy(kf + r * C, qkv_f + r * (3 * C) + C, (size_t)C * sizeof(float));
        memcpy(vf + r * C, qkv_f + r * (3 * C) + 2 * C, (size_t)C * sizeof(float));
    }

    struct base_tensor *scores = create_matrix(ctx, TYPE_FP32, seq, seq);
    attention_scores_fp32_kernel(
        scores->data,
        Q->data,
        K->data,
        seq,
        C,
        1.f / sqrtf((float)(C / cfg->n_head))
    );
    causal_mask_fp32_kernel(scores->data, seq);
    softmax_rows_fp32_kernel(scores->data, scores->data, seq, seq);

    struct base_tensor *ctx_attn = tensor_matmul(ctx, scores, V);
    struct base_tensor *attn_out = tensor_linear(ctx, ctx_attn, attn_pw, attn_pb);
    struct base_tensor *res1 = tensor_add(ctx, x, attn_out);

    struct base_tensor *ln2 = tensor_layernorm(ctx, res1, ln2_w, ln2_b, cfg->ln_eps);
    struct base_tensor *mlp_h = tensor_linear(ctx, ln2, fc_w, fc_b);
    struct base_tensor *mlp_g = tensor_gelu(ctx, mlp_h);
    struct base_tensor *mlp_o = tensor_linear(ctx, mlp_g, fc_pw, fc_pb);
    struct base_tensor *out = tensor_add(ctx, res1, mlp_o);

    return out;
}
