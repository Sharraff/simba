#include "../kernels.h"

void matmul_f64_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
)
{
    double *C = (double *)c;
    const double *A = (const double *)a;
    const double *B = (const double *)b;

    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++)
            C[i * n + j] = 0.0;

        for (int64_t p = 0; p < k; p++) {
            double a_ik = A[i * k + p];
            const double *b_row = B + p * n;

            for (int64_t j = 0; j < n; j++)
                C[i * n + j] += a_ik * b_row[j];
        }
    }
}
