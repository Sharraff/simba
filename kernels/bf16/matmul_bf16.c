#include "../kernels.h"
#include "../internal/half_bf16_convert.h"

void matmul_bf16_kernel(
    void *c,
    const void *a,
    const void *b,
    int64_t m,
    int64_t n,
    int64_t k
)
{
    uint16_t *C = (uint16_t *)c;
    const uint16_t *A = (const uint16_t *)a;
    const uint16_t *B = (const uint16_t *)b;

    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            float sum = 0.f;

            for (int64_t p = 0; p < k; p++) {
                float a_ik = bf16_bits_to_f32(A[i * k + p]);
                float b_kj = bf16_bits_to_f32(B[p * n + j]);
                sum += a_ik * b_kj;
            }

            C[i * n + j] = f32_to_bf16_bits(sum);
        }
    }
}
