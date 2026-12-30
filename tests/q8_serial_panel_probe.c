/* Direct acceptance and rejection checks for the private VNNI microkernel. */
#include <immintrin.h>
#include "ckernel_quant.h"
#define QK8_0 32
#include "../src/kernels/q8_serial_panel.h"

int probe_q8_serial_panel(const block_q8_0 *a, const block_q8_0 *w,
                          float *out, int m, int n, int k) {
    return ck_q8_try_serial_panel(a, w, out, m, n, k);
}
