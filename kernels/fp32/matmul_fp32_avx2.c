/*
 * FP32 matrix multiply using AVX2 FMA (8 floats / step along columns of C).
 * Compile with -mavx2 -mfma on x86-64 hosts.
 */
#include "../kernels.h"

#include <immintrin.h>

void matmul_fp32_kernel_avx2(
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
        float *c_row = C + i * n;

        for (int64_t j = 0; j < n; j++)
            c_row[j] = 0.f;

        for (int64_t p = 0; p < k; p++) {
            __m256 a_vec = _mm256_broadcast_ss(&A[i * k + p]);
            const float *b_row = B + p * n;
            int64_t j = 0;

            for (; j + 8 <= n; j += 8) {
                __m256 c_vec = _mm256_loadu_ps(c_row + j);
                __m256 b_vec = _mm256_loadu_ps(b_row + j);
                _mm256_storeu_ps(c_row + j, _mm256_fmadd_ps(a_vec, b_vec, c_vec));
            }

            float a_ik = A[i * k + p];
            for (; j < n; j++)
                c_row[j] += a_ik * b_row[j];
        }
    }
}
