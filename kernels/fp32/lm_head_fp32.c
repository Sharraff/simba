#include "../kernels.h"

void lm_head_fp32_kernel(
    void *logits,
    const void *hidden,
    const void *wte,
    int64_t seq,
    int64_t n_embd,
    int64_t vocab_size
)
{
    float *L = (float *)logits;
    const float *H = (const float *)hidden;
    const float *W = (const float *)wte;

    for (int64_t s = 0; s < seq; s++) {
        const float *hrow = H + s * n_embd;
        float *lrow = L + s * vocab_size;

        for (int64_t v = 0; v < vocab_size; v++) {
            const float *wrow = W + v * n_embd;
            float sum = 0.f;

            for (int64_t d = 0; d < n_embd; d++)
                sum += hrow[d] * wrow[d];

            lrow[v] = sum;
        }
    }
}
