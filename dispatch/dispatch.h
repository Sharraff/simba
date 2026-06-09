#ifndef DISPATCH_H
#define DISPATCH_H

#include <stdint.h>

#include "../runtime/tensor_runtime.h"

typedef void (*binary_kernel_fn)(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

struct binary_dispatch_table {
    binary_kernel_fn add;
    binary_kernel_fn sub;
    binary_kernel_fn mul;
    binary_kernel_fn div;
};

/* One slot per enum base_type value (0 .. TYPE_F64); entry may be NULL. */
enum { DISPATCH_BINARY_SLOTS = 9 };

extern struct binary_dispatch_table *dispatch_binary_tables[DISPATCH_BINARY_SLOTS];

typedef void (*unary_kernel_fn)(
    void *out,
    const void *a,
    int64_t n
);

struct unary_dispatch_table {
    unary_kernel_fn sigmoid;
    unary_kernel_fn gelu;
    unary_kernel_fn exp;
    unary_kernel_fn log;
    unary_kernel_fn sqrt;
    unary_kernel_fn abs_val;
    unary_kernel_fn sin;
    unary_kernel_fn cos;
    unary_kernel_fn tan;
    unary_kernel_fn tanh;
};

enum { DISPATCH_UNARY_SLOTS = 9 };

extern struct unary_dispatch_table *dispatch_unary_tables[DISPATCH_UNARY_SLOTS];

typedef void (*matmul_kernel_fn)(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

/* One slot per enum base_type value (0 .. TYPE_F64); entry may be NULL. */
enum { DISPATCH_MATMUL_SLOTS = 9 };

extern matmul_kernel_fn dispatch_matmul_kernels[DISPATCH_MATMUL_SLOTS];

typedef void (*layernorm_kernel_fn)(
    void *out,
    const void *in,
    const void *gamma,
    const void *beta,
    int64_t outer,
    int64_t norm_len,
    float eps
);

enum { DISPATCH_LAYERNORM_SLOTS = 9 };

extern layernorm_kernel_fn dispatch_layernorm_kernels[DISPATCH_LAYERNORM_SLOTS];

typedef void (*attention_kernel_fn)(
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
);

enum { DISPATCH_ATTENTION_SLOTS = 9 };

extern attention_kernel_fn dispatch_attention_kernels[DISPATCH_ATTENTION_SLOTS];

#endif
