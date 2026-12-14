// Separable antialiased Keys cubic. Torchvision v1 promotes uint8 to
// float for both passes, then clamps and rounds once at the output.
#include <math.h>
#include <stdint.h>

typedef struct {
    int start, length;
    float taps[32];
} Filter;

static float cubic(float x) {
    x = fabsf(x);
    if (x < 1)
        return (1.5f * x - 2.5f) * x * x + 1;
    return x < 2 ? ((-.5f * x + 2.5f) * x - 4) * x + 2 : 0;
}

static void filters(Filter *out, int n, int m) {
    float scale = (float)n / m;
    for (int i = 0; i < m; i++) {
        float center = (i + .5f) * scale, total = 0;
        int left = fmaxf(0, floorf(center - 2 * scale + .5f));
        int right = fminf(n, floorf(center + 2 * scale + .5f));
        out[i].start = left;
        out[i].length = right - left;
        for (int j = 0; j < right - left; j++) {
            out[i].taps[j] = cubic((left + j - center + .5f) * (1.f / scale));
            total += out[i].taps[j];
        }
        for (int j = 0; j < right - left; j++)
            out[i].taps[j] /= total;
    }
}

static int resize_rgb(const uint8_t *src, float *tmp, uint8_t *dst, int h, int w) {
    if (!((h == 224 && w == 416) || (h == 320 && w == 576)))
        return -18;
    Filter x[576], y[320];
    filters(x, 1600, w);
    filters(y, 900, h);
    for (int r = 0; r < 900; r++)
        for (int c = 0; c < w; c++)
            for (int k = 0; k < 3; k++) {
                float sum = src[r*4800 + 3*x[c].start + k] * x[c].taps[0];
                for (int j = 1; j < x[c].length; j++)
                    sum += src[r*4800 + 3*(x[c].start+j) + k] * x[c].taps[j];
                tmp[(r*w+c)*3+k] = sum;
            }
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w*3; c++) {
            float sum = tmp[y[r].start*w*3+c] * y[r].taps[0];
            for (int j = 1; j < y[r].length; j++)
                sum += tmp[(y[r].start+j)*w*3 + c] * y[r].taps[j];
            dst[r*w*3+c] = nearbyintf(fminf(255, fmaxf(0, sum)));
        }
    return 0;
}
