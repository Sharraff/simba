#include "../kernels.h"

void matmul_fp32_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
)
{
    float *C = (float *)c;
    const float *A = (const float *)a;
    const float *B = (const float *)b;

    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++)
            C[i * n + j] = 0.f;

        for (int64_t p = 0; p < k; p++) {
            float a_ik = A[i * k + p];
            const float *b_row = B + p * n;

            for (int64_t j = 0; j < n; j++)
                C[i * n + j] += a_ik * b_row[j];
        }
    }
}
