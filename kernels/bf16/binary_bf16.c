#include "../kernels.h"
#include "../internal/half_bf16_convert.h"

void add_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
)
{
    uint16_t *o = (uint16_t *)out;
    const uint16_t *x = (const uint16_t *)a;
    const uint16_t *y = (const uint16_t *)b;

    for (int64_t i = 0; i < n; i++) {
        float fx = bf16_bits_to_f32(x[i]);
        float fy = bf16_bits_to_f32(y[i]);
        o[i] = f32_to_bf16_bits(fx + fy);
    }
}

void sub_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
)
{
    uint16_t *o = (uint16_t *)out;
    const uint16_t *x = (const uint16_t *)a;
    const uint16_t *y = (const uint16_t *)b;

    for (int64_t i = 0; i < n; i++) {
        float fx = bf16_bits_to_f32(x[i]);
        float fy = bf16_bits_to_f32(y[i]);
        o[i] = f32_to_bf16_bits(fx - fy);
    }
}

void mul_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
)
{
    uint16_t *o = (uint16_t *)out;
    const uint16_t *x = (const uint16_t *)a;
    const uint16_t *y = (const uint16_t *)b;

    for (int64_t i = 0; i < n; i++) {
        float fx = bf16_bits_to_f32(x[i]);
        float fy = bf16_bits_to_f32(y[i]);
        o[i] = f32_to_bf16_bits(fx * fy);
    }
}

void div_bf16_kernel(
    void *out,
    const void *a,
    const void *b,
    int64_t n
)
{
    uint16_t *o = (uint16_t *)out;
    const uint16_t *x = (const uint16_t *)a;
    const uint16_t *y = (const uint16_t *)b;

    for (int64_t i = 0; i < n; i++) {
        float fx = bf16_bits_to_f32(x[i]);
        float fy = bf16_bits_to_f32(y[i]);
        o[i] = f32_to_bf16_bits(fx / fy);
    }
}
