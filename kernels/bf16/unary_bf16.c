#include <math.h>

#include "../kernels.h"
#include "../internal/half_bf16_convert.h"

typedef float (*unary_float_fn)(float x);

static void unary_bf16_map(
    void *out,
    const void *a,
    int64_t n,
    unary_float_fn f
)
{
    uint16_t *o = (uint16_t *)out;
    const uint16_t *x = (const uint16_t *)a;

    for (int64_t i = 0; i < n; i++) {
        float t = bf16_bits_to_f32(x[i]);
        o[i] = f32_to_bf16_bits(f(t));
    }
}

static float uf_sigmoid(float x)
{
    float t = fminf(fmaxf(x, -50.f), 50.f);
    return 1.f / (1.f + expf(-t));
}

static float uf_gelu(float x)
{
    return 0.5f * x
        * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static float uf_exp(float x)
{
    return expf(fminf(fmaxf(x, -80.f), 80.f));
}

static float uf_log(float x)
{
    return logf(fmaxf(x, 1e-37f));
}

static float uf_sqrt(float x)
{
    return sqrtf(fmaxf(x, 0.f));
}

static float uf_abs(float x)
{
    return fabsf(x);
}

static float uf_sin(float x)
{
    return sinf(x);
}

static float uf_cos(float x)
{
    return cosf(x);
}

static float uf_tan(float x)
{
    return tanf(x);
}

static float uf_tanh(float x)
{
    return tanhf(fminf(fmaxf(x, -10.f), 10.f));
}

void sigmoid_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_sigmoid);
}

void gelu_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_gelu);
}

void exp_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_exp);
}

void log_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_log);
}

void sqrt_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_sqrt);
}

void abs_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_abs);
}

void sin_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_sin);
}

void cos_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_cos);
}

void tan_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_tan);
}

void tanh_bf16_kernel(void *out, const void *a, int64_t n)
{
    unary_bf16_map(out, a, n, uf_tanh);
}
