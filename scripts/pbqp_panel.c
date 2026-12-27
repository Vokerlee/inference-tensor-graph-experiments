// Stream a 3x3 convolution to a registered FMA3 broadcast microkernel.
// KERNEL and TILE are supplied by the experiment for each linked object.
#include <math.h>
#include <stddef.h>
#include <string.h>

extern void KERNEL(size_t, size_t, size_t, const void*, size_t, const void*,
    void*, size_t, size_t, const void*);

void convolve(size_t height, size_t width, const float* image, const float* weights, float* output)
{
    const float limits[2] = { -INFINITY, INFINITY };
    enum { channels = 64, reduction = 9 * channels };
    _Alignas(64) float panel[TILE][reduction];
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; x += TILE) {
            const size_t count = width - x < TILE ? width - x : TILE;
            for (size_t i = 0; i < count; ++i) {
                for (size_t k = 0; k < 3; ++k) {
                    const size_t row = y + k - 1;
                    float* target = panel[i] + k * 3 * channels;
                    if (row >= height) {
                        memset(target, 0, 3 * channels * sizeof(float));
                        continue;
                    }
                    const float* line = image + row * width * channels;
                    const size_t column = x + i;
                    if (column > 0 && column + 1 < width) {
                        memcpy(target, line + (column - 1) * channels, 3 * channels * sizeof(float));
                    } else {
                        for (size_t j = 0; j < 3; ++j) {
                            const size_t source = column + j - 1;
                            if (source < width)
                                memcpy(target + j * channels, line + source * channels,
                                    channels * sizeof(float));
                            else
                                memset(target + j * channels, 0, channels * sizeof(float));
                        }
                    }
                }
            }
            KERNEL(count, channels, reduction * sizeof(float), panel, reduction * sizeof(float),
                weights, output + (y * width + x) * channels, channels * sizeof(float),
                16 * sizeof(float), limits);
        }
    }
}
