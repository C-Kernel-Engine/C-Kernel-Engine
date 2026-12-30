#ifndef CK_E4M3FN_H
#define CK_E4M3FN_H

#include <math.h>

/* E4M3FN has a finite exponent-15 range except for mantissa 7. */
static inline float ck_e4m3fn(unsigned byte)
{
    const unsigned magnitude = byte & 127u, e = magnitude >> 3, m = magnitude & 7;
    if (magnitude == 127) return NAN;
    const float value = e ? ldexpf((float)(8 + m), (int)e - 10) : (float)m / 512;
    return byte & 128 ? -value : value;
}

#endif
