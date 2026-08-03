#include "../kernels.h"

void embedding_lookup_fp32_kernel(
    void *out,
    const int32_t *ids,
    int64_t n,
    const void *table,
    int64_t vocab_size,
    int64_t dim
)
{
    float *O = (float *)out;
    const float *T = (const float *)table;

    for (int64_t i = 0; i < n; i++) {
        int32_t id = ids[i];
        const float *row = T;

        if (id < 0 || id >= vocab_size) {
            for (int64_t d = 0; d < dim; d++)
                O[i * dim + d] = 0.f;
            continue;
        }

        row = T + (int64_t)id * dim;
        for (int64_t d = 0; d < dim; d++)
            O[i * dim + d] = row[d];
    }
}
