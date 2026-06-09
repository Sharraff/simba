#include "opps.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "tensor_runtime.h"
#include "kernels.h"
#include "../kernels/internal/half_bf16_convert.h"


// compare tensor shapes
static int tensor_same_shape(
    const struct base_tensor *a,
    const struct base_tensor *b
)
{
    if (!a || !b || !a->shape || !b->shape)
        return 0;
    if (a->num_dims != b->num_dims)
        return 0;
    for (int i = 0; i < a->num_dims; i++) {
        if (a->shape[i] != b->shape[i])
            return 0;
    }
    return 1;
}

enum tensor_binary_op {
    TENSOR_BINARY_ADD,
    TENSOR_BINARY_SUB,
    TENSOR_BINARY_MUL,
    TENSOR_BINARY_DIV,
};

static struct base_tensor *tensor_binary_dispatch(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b,
    enum tensor_binary_op opp
)
{
    if (!a || !b)
        return NULL;

    if (a->dtype != b->dtype)
        return NULL;

    if (!tensor_same_shape(a, b))
        return NULL;

    if ((int)a->dtype < 0 || (int)a->dtype >= DISPATCH_BINARY_SLOTS)
        return NULL;

    struct binary_dispatch_table *table = dispatch_binary_tables[a->dtype];
    if (!table)
        return NULL;

    binary_kernel_fn fn = NULL;
    switch (opp) {
    case TENSOR_BINARY_ADD:
        fn = table->add;
        break;
    case TENSOR_BINARY_SUB:
        fn = table->sub;
        break;
    case TENSOR_BINARY_MUL:
        fn = table->mul;
        break;
    case TENSOR_BINARY_DIV:
        fn = table->div;
        break;
    default:
        return NULL;
    }

    if (!fn)
        return NULL;

    struct base_tensor *out =
        create_tensor(ctx, a->dtype, a->shape, a->num_dims);

    if (!out)
        return NULL;

    fn(out->data, a->data, b->data, a->num_of_elem);

    return out;
}

struct base_tensor *tensor_add(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
)
{
    return tensor_binary_dispatch(ctx, a, b, TENSOR_BINARY_ADD);
}

struct base_tensor *tensor_sub(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
)
{
    return tensor_binary_dispatch(ctx, a, b, TENSOR_BINARY_SUB);
}

struct base_tensor *tensor_div(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
)
{
    return tensor_binary_dispatch(ctx, a, b, TENSOR_BINARY_DIV);
}

struct base_tensor *tensor_mul(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
)
{
    return tensor_binary_dispatch(ctx, a, b, TENSOR_BINARY_MUL);
}

static size_t dtype_elem_bytes(enum base_type t)
{
    switch (t) {
    case TYPE_FP32:
        return 4;
    case TYPE_FP16:
    case TYPE_BF16:
        return 2;
    case TYPE_FP8:
    case TYPE_I8:
        return 1;
    case TYPE_I16:
        return 2;
    case TYPE_I32:
        return 4;
    case TYPE_I64:
        return 8;
    case TYPE_F64:
        return 8;
    default:
        return 0;
    }
}

static struct base_tensor *tensor_unary_dispatch(
    struct context *ctx,
    struct base_tensor *a,
    enum tensor_unary_op op
)
{
    if (!a || !a->data)
        return NULL;

    if ((int)a->dtype < 0 || (int)a->dtype >= DISPATCH_UNARY_SLOTS)
        return NULL;

    struct unary_dispatch_table *tab = dispatch_unary_tables[a->dtype];
    if (!tab)
        return NULL;

    unary_kernel_fn fn = NULL;
    switch (op) {
    case TENSOR_UNARY_SIGMOID:
        fn = tab->sigmoid;
        break;
    case TENSOR_UNARY_GELU:
        fn = tab->gelu;
        break;
    case TENSOR_UNARY_EXP:
        fn = tab->exp;
        break;
    case TENSOR_UNARY_LOG:
        fn = tab->log;
        break;
    case TENSOR_UNARY_SQRT:
        fn = tab->sqrt;
        break;
    case TENSOR_UNARY_ABS:
        fn = tab->abs_val;
        break;
    case TENSOR_UNARY_SIN:
        fn = tab->sin;
        break;
    case TENSOR_UNARY_COS:
        fn = tab->cos;
        break;
    case TENSOR_UNARY_TAN:
        fn = tab->tan;
        break;
    case TENSOR_UNARY_TANH:
        fn = tab->tanh;
        break;
    default:
        return NULL;
    }

    if (!fn)
        return NULL;

    struct base_tensor *out =
        create_tensor(ctx, a->dtype, a->shape, a->num_dims);

    if (!out)
        return NULL;

    fn(out->data, a->data, a->num_of_elem);
    return out;
}

struct base_tensor *tensor_unary(
    struct context *ctx,
    struct base_tensor *a,
    enum tensor_unary_op op
)
{
    return tensor_unary_dispatch(ctx, a, op);
}

struct base_tensor *tensor_transpose(struct context *ctx, struct base_tensor *a)
{
    if (!a || a->num_dims != 2 || !a->shape || !a->data)
        return NULL;

    size_t esz = dtype_elem_bytes(a->dtype);
    if (esz == 0)
        return NULL;

    int64_t rows = a->shape[0];
    int64_t cols = a->shape[1];
    int64_t new_shape[2] = { cols, rows };

    struct base_tensor *out =
        create_tensor(ctx, a->dtype, new_shape, 2);

    if (!out)
        return NULL;

    transpose_2d_elements(out->data, a->data, rows, cols, esz);
    return out;
}

static void softmax_float_buffer(float *dst, const float *src, int64_t n)
{
    if (n <= 0)
        return;

    float m = src[0];
    for (int64_t i = 1; i < n; i++)
        m = fmaxf(m, src[i]);

    float s = 0.f;
    for (int64_t i = 0; i < n; i++) {
        dst[i] = expf(fminf(fmaxf(src[i] - m, -80.f), 80.f));
        s += dst[i];
    }

    if (s > 0.f) {
        for (int64_t i = 0; i < n; i++)
            dst[i] /= s;
    }
}

struct base_tensor *tensor_softmax(struct context *ctx, struct base_tensor *a)
{
    if (!a || !a->data)
        return NULL;

    int64_t n = a->num_of_elem;
    if (n <= 0)
        return NULL;

    struct base_tensor *out =
        create_tensor(ctx, a->dtype, a->shape, a->num_dims);

    if (!out)
        return NULL;

    switch (a->dtype) {
    case TYPE_FP32: {
        softmax_float_buffer(
            (float *)out->data,
            (const float *)a->data,
            n
        );
        break;
    }
    case TYPE_FP16: {
        float *buf = (float *)malloc((size_t)n * sizeof(float));
        if (!buf) {
            tensor_destroy(out);
            return NULL;
        }
        const uint16_t *x = (const uint16_t *)a->data;
        uint16_t *o = (uint16_t *)out->data;
        for (int64_t i = 0; i < n; i++)
            buf[i] = f16_bits_to_f32(x[i]);
        softmax_float_buffer(buf, buf, n);
        for (int64_t i = 0; i < n; i++)
            o[i] = f32_to_f16_bits(buf[i]);
        free(buf);
        break;
    }
    case TYPE_BF16: {
        float *buf = (float *)malloc((size_t)n * sizeof(float));
        if (!buf) {
            tensor_destroy(out);
            return NULL;
        }
        const uint16_t *x = (const uint16_t *)a->data;
        uint16_t *o = (uint16_t *)out->data;
        for (int64_t i = 0; i < n; i++)
            buf[i] = bf16_bits_to_f32(x[i]);
        softmax_float_buffer(buf, buf, n);
        for (int64_t i = 0; i < n; i++)
            o[i] = f32_to_bf16_bits(buf[i]);
        free(buf);
        break;
    }
    default:
        tensor_destroy(out);
        (void)ctx;
        return NULL;
    }

    (void)ctx;
    return out;
}

struct base_tensor *tensor_matmul(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
)
{
    if (!a || !b || !a->data || !b->data)
        return NULL;

    if (a->num_dims != 2 || b->num_dims != 2 || !a->shape || !b->shape)
        return NULL;

    if (a->dtype != b->dtype)
        return NULL;

    int64_t m = a->shape[0];
    int64_t k_a = a->shape[1];
    int64_t k_b = b->shape[0];
    int64_t n = b->shape[1];

    if (k_a != k_b)
        return NULL;

    if ((int)a->dtype < 0 || (int)a->dtype >= DISPATCH_MATMUL_SLOTS)
        return NULL;

    matmul_kernel_fn fn = dispatch_matmul_kernels[a->dtype];
    if (!fn)
        return NULL;

    int64_t out_shape[2] = { m, n };
    struct base_tensor *out =
        create_tensor(ctx, a->dtype, out_shape, 2);

    if (!out)
        return NULL;

    fn(out->data, a->data, b->data, m, n, k_a);
    out->op = OPP_MATMUL;
    out->src[0] = a;
    out->src[1] = b;
    return out;
}

struct base_tensor *tensor_gelu(
    struct context *ctx,
    struct base_tensor *a
)
{
    struct base_tensor *out =
        tensor_unary(ctx, a, TENSOR_UNARY_GELU);

    if (out)
        out->op = OPP_GELU;

    return out;
}

struct base_tensor *tensor_layernorm(
    struct context *ctx,
    struct base_tensor *x,
    struct base_tensor *gamma,
    struct base_tensor *beta,
    float eps
)
{
    if (!x || !gamma || !beta || !x->data || !gamma->data || !beta->data)
        return NULL;

    if (x->num_dims < 1 || !x->shape || gamma->num_dims != 1 || beta->num_dims != 1)
        return NULL;

    if (x->dtype != gamma->dtype || x->dtype != beta->dtype)
        return NULL;

    int64_t norm_len = x->shape[x->num_dims - 1];
    if (gamma->shape[0] != norm_len || beta->shape[0] != norm_len)
        return NULL;
    if (norm_len <= 0 || x->num_of_elem % norm_len != 0)
        return NULL;

    if ((int)x->dtype < 0 || (int)x->dtype >= DISPATCH_LAYERNORM_SLOTS)
        return NULL;

    layernorm_kernel_fn fn = dispatch_layernorm_kernels[x->dtype];
    if (!fn)
        return NULL;

    struct base_tensor *out =
        create_tensor(ctx, x->dtype, x->shape, x->num_dims);

    if (!out)
        return NULL;

    int64_t outer = x->num_of_elem / norm_len;
    float use_eps = eps > 0.f ? eps : 1e-5f;

    fn(
        out->data,
        x->data,
        gamma->data,
        beta->data,
        outer,
        norm_len,
        use_eps
    );

    out->op = OPP_LAYERNORM;
    out->src[0] = x;
    out->src[1] = gamma;
    out->src[2] = beta;
    out->op_param0 = use_eps;
    return out;
}

struct base_tensor *tensor_attention(
    struct context *ctx,
    struct base_tensor *q,
    struct base_tensor *k,
    struct base_tensor *v,
    struct base_tensor *wo,
    int causal,
    float scale
)
{
    if (!q || !k || !v || !wo)
        return NULL;

    if (q->num_dims != 2 || k->num_dims != 2 || v->num_dims != 2 ||
        wo->num_dims != 2)
        return NULL;

    if (!q->shape || !k->shape || !v->shape || !wo->shape)
        return NULL;

    if (q->dtype != k->dtype || q->dtype != v->dtype || q->dtype != wo->dtype)
        return NULL;

    int64_t seq = q->shape[0];
    int64_t d_k = q->shape[1];
    int64_t d_v = v->shape[1];
    int64_t d_out = wo->shape[1];

    if (k->shape[0] != seq || k->shape[1] != d_k)
        return NULL;
    if (v->shape[0] != seq || wo->shape[0] != d_v)
        return NULL;

    if ((int)q->dtype < 0 || (int)q->dtype >= DISPATCH_ATTENTION_SLOTS)
        return NULL;

    attention_kernel_fn fn = dispatch_attention_kernels[q->dtype];
    if (!fn)
        return NULL;

    int64_t out_shape[2] = { seq, d_out };
    struct base_tensor *out =
        create_tensor(ctx, q->dtype, out_shape, 2);

    if (!out)
        return NULL;

    void *workspace = NULL;
    if (q->dtype == TYPE_FP32) {
        size_t ws = attention_fp32_workspace_bytes(seq, d_v);
        workspace = malloc(ws);
        if (!workspace) {
            tensor_destroy(out);
            return NULL;
        }
    }

    fn(
        out->data,
        q->data,
        k->data,
        v->data,
        wo->data,
        seq,
        d_k,
        d_v,
        d_out,
        causal,
        scale,
        workspace
    );

    free(workspace);

    out->op = OPP_ATTENTION;
    out->src[0] = q;
    out->src[1] = k;
    out->src[2] = v;
    out->src[3] = wo;
    out->op_flags = causal ? 1 : 0;
    out->op_param0 = scale;
    return out;
}
