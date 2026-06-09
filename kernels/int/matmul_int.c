#include "../kernels.h"

void matmul_i8_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
)
{
    int8_t *C = (int8_t *)c;
    const int8_t *A = (const int8_t *)a;
    const int8_t *B = (const int8_t *)b;

    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            int32_t sum = 0;

            for (int64_t p = 0; p < k; p++)
                sum += (int32_t)A[i * k + p] * (int32_t)B[p * n + j];

            C[i * n + j] = (int8_t)sum;
        }
    }
}

void matmul_i16_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
)
{
    int16_t *C = (int16_t *)c;
    const int16_t *A = (const int16_t *)a;
    const int16_t *B = (const int16_t *)b;

    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            int32_t sum = 0;

            for (int64_t p = 0; p < k; p++)
                sum += (int32_t)A[i * k + p] * (int32_t)B[p * n + j];

            C[i * n + j] = (int16_t)sum;
        }
    }
}

void matmul_i32_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
)
{
    int32_t *C = (int32_t *)c;
    const int32_t *A = (const int32_t *)a;
    const int32_t *B = (const int32_t *)b;

    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            int64_t sum = 0;

            for (int64_t p = 0; p < k; p++)
                sum += (int64_t)A[i * k + p] * (int64_t)B[p * n + j];

            C[i * n + j] = (int32_t)sum;
        }
    }
}

void matmul_i64_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
)
{
    int64_t *C = (int64_t *)c;
    const int64_t *A = (const int64_t *)a;
    const int64_t *B = (const int64_t *)b;

#if defined(__SIZEOF_INT128__)
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            __int128 sum = 0;

            for (int64_t p = 0; p < k; p++)
                sum += (__int128)A[i * k + p] * (__int128)B[p * n + j];

            C[i * n + j] = (int64_t)sum;
        }
    }
#else
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double sum = 0.0;

            for (int64_t p = 0; p < k; p++)
                sum += (double)A[i * k + p] * (double)B[p * n + j];

            C[i * n + j] = (int64_t)sum;
        }
    }
#endif
}
