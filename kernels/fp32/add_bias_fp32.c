#include "../kernels.h"

void add_bias_rows_fp32_kernel(
    void *out,
    const void *in,
    const void *bias,
    int64_t rows,
    int64_t cols
)
{
    float *O = (float *)out;
    const float *X = (const float *)in;
    const float *B = (const float *)bias;

    for (int64_t r = 0; r < rows; r++) {
        for (int64_t c = 0; c < cols; c++)
            O[r * cols + c] = X[r * cols + c] + B[c];
    }
}
