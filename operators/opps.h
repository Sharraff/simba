#ifndef OPPS_H
#define OPPS_H

#include "stdio.h"
#include "stdlib.h"

struct context;
struct base_tensor;

#ifdef __cplusplus
extern "C" {
#endif

enum base_opps {
    OPP_ADD = 1,
    OPP_SUB = 2,
    OPP_DIV = 3,
    OPP_MUL = 4,
    OPP_TRANSPOSE = 5,
    OPP_SIGMOID = 6,
    OPP_SOFTMAX = 7,
    OPP_GELU = 8,
    OPP_CONCAT = 9,
    OPP_MATMUL = 10,
    OPP_RESHAPE = 11,
    OPP_VIEW = 12,
    OPP_LAYERNORM = 13,
    OPP_ATTENTION = 14
};

// binary tensor operations

struct base_tensor *tensor_add(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
);

struct base_tensor *tensor_sub(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
);

struct base_tensor *tensor_div(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
);

struct base_tensor *tensor_mul(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
);

enum tensor_unary_op {
    TENSOR_UNARY_SIGMOID = 0,
    TENSOR_UNARY_GELU,
    TENSOR_UNARY_EXP,
    TENSOR_UNARY_LOG,
    TENSOR_UNARY_SQRT,
    TENSOR_UNARY_ABS,
    TENSOR_UNARY_SIN,
    TENSOR_UNARY_COS,
    TENSOR_UNARY_TAN,
    TENSOR_UNARY_TANH,
};

struct base_tensor *tensor_unary(
    struct context *ctx,
    struct base_tensor *a,
    enum tensor_unary_op op
);

/* 2D row-major transpose: out shape [cols, rows]. */
struct base_tensor *tensor_transpose(struct context *ctx, struct base_tensor *a);

/*
 * Softmax over the whole tensor (flattened), numerically stable.
 * Supported: TYPE_FP32, TYPE_FP16, TYPE_BF16.
 */
struct base_tensor *tensor_softmax(struct context *ctx, struct base_tensor *a);

/*
 * Matrix multiply: C = A * B for 2D row-major tensors.
 * A shape [M,K], B shape [K,N] -> C shape [M,N].
 * Supported dtypes: all types with a registered matmul kernel.
 */
struct base_tensor *tensor_matmul(
    struct context *ctx,
    struct base_tensor *a,
    struct base_tensor *b
);

struct base_tensor *tensor_gelu(struct context *ctx, struct base_tensor *a);

struct base_tensor *tensor_layernorm(
    struct context *ctx,
    struct base_tensor *x,
    struct base_tensor *gamma,
    struct base_tensor *beta,
    float eps
);

/*
 * Scaled dot-product attention with optional causal mask and output projection.
 * Q,K: [seq, d_k], V: [seq, d_v], W_o: [d_v, d_out] -> out [seq, d_out].
 * scale == 0 uses 1/sqrt(d_k).
 */
struct base_tensor *tensor_attention(
    struct context *ctx,
    struct base_tensor *q,
    struct base_tensor *k,
    struct base_tensor *v,
    struct base_tensor *wo,
    int causal,
    float scale
);

#ifdef __cplusplus
}
#endif

#endif /* OPPS_H */