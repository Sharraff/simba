#include <math.h>

#include "../kernels.h"

void softmax_rows_fp32_kernel(
    void *out,
    const void *in,
    int64_t rows,
    int64_t cols
)
{
    float *dst = (float *)out;
    const float *src = (const float *)in;

    for (int64_t r = 0; r < rows; r++) {
        const float *row = src + r * cols;
        float *row_out = dst + r * cols;

        float m = row[0];
        for (int64_t c = 1; c < cols; c++)
            m = fmaxf(m, row[c]);

        float s = 0.f;
        for (int64_t c = 0; c < cols; c++) {
            row_out[c] = expf(fminf(fmaxf(row[c] - m, -80.f), 80.f));
            s += row_out[c];
        }

        if (s > 0.f) {
            for (int64_t c = 0; c < cols; c++)
                row_out[c] /= s;
        }
    }
}
