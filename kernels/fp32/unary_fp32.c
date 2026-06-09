#include <math.h>

#include "../kernels.h"

void sigmoid_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++) {
        float t = fminf(fmaxf(x[i], -80.f), 80.f);
        o[i] = 1.f / (1.f + expf(-t));
    }
}

void gelu_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++) {
        float v = x[i];
        o[i] = 0.5f * v
            * (1.f
               + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
}

void exp_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = expf(fminf(fmaxf(x[i], -80.f), 80.f));
}

void log_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = logf(fmaxf(x[i], 1e-37f));
}

void sqrt_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = sqrtf(fmaxf(x[i], 0.f));
}

void abs_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = fabsf(x[i]);
}

void sin_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = sinf(x[i]);
}

void cos_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = cosf(x[i]);
}

void tan_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = tanf(x[i]);
}

void tanh_fp32_kernel(void *out, const void *a, int64_t n)
{
    float *o = (float *)out;
    const float *x = (const float *)a;
    for (int64_t i = 0; i < n; i++)
        o[i] = tanhf(fminf(fmaxf(x[i], -10.f), 10.f));
}
