#include <stdint.h>
#include <string.h>

void transpose_2d_elements(
    void *out,
    const void *in,
    int64_t rows,
    int64_t cols,
    size_t elem_bytes
)
{
    const unsigned char *src = (const unsigned char *)in;
    unsigned char *dst = (unsigned char *)out;

    if (elem_bytes == 0 || rows <= 0 || cols <= 0)
        return;

    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            memcpy(
                dst + ((size_t)j * (size_t)rows + (size_t)i) * elem_bytes,
                src + ((size_t)i * (size_t)cols + (size_t)j) * elem_bytes,
                elem_bytes
            );
        }
    }
}
