#include "dispatch.h"

#include <stddef.h>

#include "../kernels/kernels.h"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__NVCC__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_cpu_supports)
#define USE_RUNTIME_AVX2 1
#endif
#elif defined(__GNUC__) && __GNUC__ >= 6
#define USE_RUNTIME_AVX2 1
#endif
#endif

static struct binary_dispatch_table fp32_binary;

static void fp32_dispatch_init(void)
{
#ifdef USE_RUNTIME_AVX2
    if (__builtin_cpu_supports("avx2")) {
        fp32_binary.add = add_fp32_kernel_avx2;
        fp32_binary.sub = sub_fp32_kernel_avx2;
        fp32_binary.mul = mul_fp32_kernel_avx2;
        fp32_binary.div = div_fp32_kernel_avx2;
        return;
    }
#endif
    fp32_binary.add = add_fp32_kernel;
    fp32_binary.sub = sub_fp32_kernel;
    fp32_binary.mul = mul_fp32_kernel;
    fp32_binary.div = div_fp32_kernel;
}

static void fp32_matmul_dispatch_init(void)
{
#ifdef USE_RUNTIME_AVX2
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        dispatch_matmul_kernels[TYPE_FP32] = matmul_fp32_kernel_avx2;
        return;
    }
#endif
    dispatch_matmul_kernels[TYPE_FP32] = matmul_fp32_kernel;
}

static void __attribute__((constructor)) dispatch_init(void)
{
    fp32_dispatch_init();
    fp32_matmul_dispatch_init();
}

static struct binary_dispatch_table fp16_binary = {
    .add = add_fp16_kernel,
    .sub = sub_fp16_kernel,
    .mul = mul_fp16_kernel,
    .div = div_fp16_kernel,
};

static struct binary_dispatch_table bf16_binary = {
    .add = add_bf16_kernel,
    .sub = sub_bf16_kernel,
    .mul = mul_bf16_kernel,
    .div = div_bf16_kernel,
};

struct binary_dispatch_table *dispatch_binary_tables[DISPATCH_BINARY_SLOTS] = {
    [TYPE_FP32] = &fp32_binary,
    [TYPE_FP16] = &fp16_binary,
    [TYPE_BF16] = &bf16_binary,
};

static struct unary_dispatch_table fp32_unary = {
    .sigmoid = sigmoid_fp32_kernel,
    .gelu = gelu_fp32_kernel,
    .exp = exp_fp32_kernel,
    .log = log_fp32_kernel,
    .sqrt = sqrt_fp32_kernel,
    .abs_val = abs_fp32_kernel,
    .sin = sin_fp32_kernel,
    .cos = cos_fp32_kernel,
    .tan = tan_fp32_kernel,
    .tanh = tanh_fp32_kernel,
};

static struct unary_dispatch_table fp16_unary = {
    .sigmoid = sigmoid_fp16_kernel,
    .gelu = gelu_fp16_kernel,
    .exp = exp_fp16_kernel,
    .log = log_fp16_kernel,
    .sqrt = sqrt_fp16_kernel,
    .abs_val = abs_fp16_kernel,
    .sin = sin_fp16_kernel,
    .cos = cos_fp16_kernel,
    .tan = tan_fp16_kernel,
    .tanh = tanh_fp16_kernel,
};

static struct unary_dispatch_table bf16_unary = {
    .sigmoid = sigmoid_bf16_kernel,
    .gelu = gelu_bf16_kernel,
    .exp = exp_bf16_kernel,
    .log = log_bf16_kernel,
    .sqrt = sqrt_bf16_kernel,
    .abs_val = abs_bf16_kernel,
    .sin = sin_bf16_kernel,
    .cos = cos_bf16_kernel,
    .tan = tan_bf16_kernel,
    .tanh = tanh_bf16_kernel,
};

struct unary_dispatch_table *dispatch_unary_tables[DISPATCH_UNARY_SLOTS] = {
    [TYPE_FP32] = &fp32_unary,
    [TYPE_FP16] = &fp16_unary,
    [TYPE_BF16] = &bf16_unary,
};

matmul_kernel_fn dispatch_matmul_kernels[DISPATCH_MATMUL_SLOTS] = {
    [TYPE_FP32] = matmul_fp32_kernel,
    [TYPE_FP16] = matmul_fp16_kernel,
    [TYPE_BF16] = matmul_bf16_kernel,
    [TYPE_I8] = matmul_i8_kernel,
    [TYPE_I16] = matmul_i16_kernel,
    [TYPE_I32] = matmul_i32_kernel,
    [TYPE_I64] = matmul_i64_kernel,
    [TYPE_F64] = matmul_f64_kernel,
};

layernorm_kernel_fn dispatch_layernorm_kernels[DISPATCH_LAYERNORM_SLOTS] = {
    [TYPE_FP32] = layernorm_fp32_kernel,
    [TYPE_FP16] = layernorm_fp16_kernel,
    [TYPE_BF16] = layernorm_bf16_kernel,
};

attention_kernel_fn dispatch_attention_kernels[DISPATCH_ATTENTION_SLOTS] = {
    [TYPE_FP32] = attention_fp32_kernel,
    [TYPE_FP16] = attention_fp16_kernel,
    [TYPE_BF16] = attention_bf16_kernel,
};
