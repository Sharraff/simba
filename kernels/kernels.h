#ifndef KERNELS_H
#define KERNELS_H

#include <stddef.h>
#include <stdint.h>

void add_fp32_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void sub_fp32_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void mul_fp32_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void div_fp32_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
void add_fp32_kernel_avx2(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void sub_fp32_kernel_avx2(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void mul_fp32_kernel_avx2(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void div_fp32_kernel_avx2(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);
#endif

void add_fp16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void sub_fp16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void mul_fp16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void div_fp16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void add_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void sub_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void mul_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

void div_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
);

/* --- Unary elementwise (out[i] = f(a[i])) --- */

void sigmoid_fp32_kernel(void *out, const void *a, int64_t n);
void gelu_fp32_kernel(void *out, const void *a, int64_t n);
void exp_fp32_kernel(void *out, const void *a, int64_t n);
void log_fp32_kernel(void *out, const void *a, int64_t n);
void sqrt_fp32_kernel(void *out, const void *a, int64_t n);
void abs_fp32_kernel(void *out, const void *a, int64_t n);
void sin_fp32_kernel(void *out, const void *a, int64_t n);
void cos_fp32_kernel(void *out, const void *a, int64_t n);
void tan_fp32_kernel(void *out, const void *a, int64_t n);
void tanh_fp32_kernel(void *out, const void *a, int64_t n);

void sigmoid_fp16_kernel(void *out, const void *a, int64_t n);
void gelu_fp16_kernel(void *out, const void *a, int64_t n);
void exp_fp16_kernel(void *out, const void *a, int64_t n);
void log_fp16_kernel(void *out, const void *a, int64_t n);
void sqrt_fp16_kernel(void *out, const void *a, int64_t n);
void abs_fp16_kernel(void *out, const void *a, int64_t n);
void sin_fp16_kernel(void *out, const void *a, int64_t n);
void cos_fp16_kernel(void *out, const void *a, int64_t n);
void tan_fp16_kernel(void *out, const void *a, int64_t n);
void tanh_fp16_kernel(void *out, const void *a, int64_t n);

void sigmoid_bf16_kernel(void *out, const void *a, int64_t n);
void gelu_bf16_kernel(void *out, const void *a, int64_t n);
void exp_bf16_kernel(void *out, const void *a, int64_t n);
void log_bf16_kernel(void *out, const void *a, int64_t n);
void sqrt_bf16_kernel(void *out, const void *a, int64_t n);
void abs_bf16_kernel(void *out, const void *a, int64_t n);
void sin_bf16_kernel(void *out, const void *a, int64_t n);
void cos_bf16_kernel(void *out, const void *a, int64_t n);
void tan_bf16_kernel(void *out, const void *a, int64_t n);
void tanh_bf16_kernel(void *out, const void *a, int64_t n);

void transpose_2d_elements(
    void *out,
    const void *in,
    int64_t rows,
    int64_t cols,
    size_t elem_bytes
);

/* --- Matrix multiply: C[M,N] = A[M,K] * B[K,N], row-major --- */

void matmul_fp32_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
void matmul_fp32_kernel_avx2(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);
#endif

void matmul_fp16_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

void matmul_bf16_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

void matmul_f64_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

void matmul_i8_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

void matmul_i16_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

void matmul_i32_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

void matmul_i64_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
);

void embedding_lookup_fp32_kernel(
    void *out,
    const int32_t *ids,
    int64_t n,
    const void *table,
    int64_t vocab_size,
    int64_t dim
);

void lm_head_fp32_kernel(
    void *logits,
    const void *hidden,
    const void *wte,
    int64_t seq,
    int64_t n_embd,
    int64_t vocab_size
);

void add_bias_rows_fp32_kernel(
    void *out,
    const void *in,
    const void *bias,
    int64_t rows,
    int64_t cols
);

/* --- Row-wise softmax: each row of [rows, cols] independently --- */

void softmax_rows_fp32_kernel(
    void *out,
    const void *in,
    int64_t rows,
    int64_t cols
);

/* --- LayerNorm over the last axis: x shape [outer, norm_len] --- */

void layernorm_fp32_kernel(
    void *out,
    const void *in,
    const void *gamma,
    const void *beta,
    int64_t outer,
    int64_t norm_len,
    float eps
);

void layernorm_fp16_kernel(
    void *out,
    const void *in,
    const void *gamma,
    const void *beta,
    int64_t outer,
    int64_t norm_len,
    float eps
);

void layernorm_bf16_kernel(
    void *out,
    const void *in,
    const void *gamma,
    const void *beta,
    int64_t outer,
    int64_t norm_len,
    float eps
);

/* --- Scaled dot-product attention building blocks --- */

void attention_scores_fp32_kernel(
    void *scores,
    const void *q,
    const void *k,
    int64_t seq,
    int64_t d_k,
    float scale
);

void causal_mask_fp32_kernel(
    void *scores,
    int64_t seq
);

void attention_weighted_sum_fp32_kernel(
    void *out,
    const void *weights,
    const void *v,
    int64_t seq,
    int64_t d_v
);

void attention_output_proj_fp32_kernel(
    void *out,
    const void *context,
    const void *wo,
    int64_t seq,
    int64_t d_v,
    int64_t d_out
);

size_t attention_fp32_workspace_bytes(
    int64_t seq,
    int64_t d_v
);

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
);

void attention_scores_fp16_kernel(
    void *scores,
    const void *q,
    const void *k,
    int64_t seq,
    int64_t d_k,
    float scale
);

void causal_mask_fp16_kernel(
    void *scores,
    int64_t seq
);

void attention_fp16_kernel(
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

void attention_scores_bf16_kernel(
    void *scores,
    const void *q,
    const void *k,
    int64_t seq,
    int64_t d_k,
    float scale
);

void causal_mask_bf16_kernel(
    void *scores,
    int64_t seq
);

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
);

#endif
