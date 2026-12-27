#include "checked_float_buffer.h"
#include <string.h>

/* GGUF type IDs. Keep quantized rows in their source representation and
 * delegate arithmetic to the ordered checked projection providers. */
typedef int projection(const float *, size_t, const void *, size_t,
                       float *, size_t, size_t, size_t, size_t);
#define PROJECTIONS(X) \
    X(8, q8_0, 272) X(10, q2_k, 84) X(11, q3_k, 110) X(12, q4_k, 144) \
    X(13, q5_k, 176) X(14, q6_k, 210) X(16, iq2_xxs, 66) X(17, iq2_xs, 74) \
    X(18, iq3_xxs, 98) X(19, iq1_s, 50) X(21, iq3_s, 110) X(22, iq2_s, 82) \
    X(23, iq4_xs, 136) X(29, iq1_m, 56)
#define DECLARE(id, name, size) extern projection linear_rows_##name##_checked_f32;
PROJECTIONS(DECLARE)
#undef DECLARE
struct format { projection *run; size_t bytes_per_256; };
#define ENTRY(id, name, size) [id] = {linear_rows_##name##_checked_f32, size},
static const struct format formats[] = { PROJECTIONS(ENTRY) };
#undef ENTRY
#undef PROJECTIONS

int clamped_swiglu_rows_checked_f32(const float *, size_t, const float *, size_t,
                                   float *, size_t, size_t, float);

int routed_packed_clamped_checked_f32(
    const float *hidden, size_t hidden_elements, const int32_t *ids, size_t ids_elements,
    const float *routes, size_t routes_elements, const int32_t *lookup, size_t lookup_elements,
    const void *gate, size_t gate_bytes, const void *up, size_t up_bytes,
    const void *down, size_t down_bytes, const void *shared_gate, size_t shared_gate_bytes,
    const void *shared_up, size_t shared_up_bytes, const void *shared_down, size_t shared_down_bytes,
    float *output, size_t output_elements, size_t width, size_t inner, size_t experts,
    size_t slots, size_t top_k, size_t gate_type, size_t up_type, size_t down_type,
    size_t shared_gate_type, size_t shared_up_type, size_t shared_down_type)
{
    /* Bounded one-token CPU reference. Only resident experts need a slot. */
    if (!width || width > 4096 || width%256 || !inner || inner > 2048 || inner%256 ||
        !top_k || top_k > slots || slots > experts || experts > 256 ||
        hidden_elements < width || ids_elements < top_k || routes_elements < top_k ||
        lookup_elements < experts || output_elements < width) return -2;
    if (!ck_checked_region(output,width)) return -1;
    const float *args[] = {hidden,(const float *)(const void *)ids,routes,
                           (const float *)(const void *)lookup};
    size_t sizes[] = {width,top_k,top_k,experts};
    for (size_t j = 0; j < 4; ++j)
        if (!ck_checked_region(args[j],sizes[j]) || ck_checked_overlap(args[j],sizes[j],output,width))
            return -1;
    if (!ck_checked_finite(routes,top_k)) return -3;
    const size_t types[] = {gate_type,up_type,down_type,shared_gate_type,shared_up_type,shared_down_type};
    const size_t bytes[] = {gate_bytes,up_bytes,down_bytes,shared_gate_bytes,shared_up_bytes,shared_down_bytes};
    const unsigned char *weights[] = {gate,up,down,shared_gate,shared_up,shared_down};
    size_t stride[6];
    for (size_t j = 0; j < 6; ++j) {
        if (types[j] >= sizeof(formats)/sizeof(formats[0]) || !formats[types[j]].run) return -2;
        stride[j] = (width*inner/256)*formats[types[j]].bytes_per_256;
        if (bytes[j] != stride[j]*(j < 3 ? slots : 1)) return -2;
        uintptr_t addr = (uintptr_t)weights[j], dst = (uintptr_t)output;
        if (!addr || addr > UINTPTR_MAX-bytes[j] ||
            (addr < dst+width*sizeof(float) && dst < addr+bytes[j])) return -1;
    }
    unsigned char used[256] = {0};
    for (size_t i = 0; i < top_k; ++i) {
        if (ids[i] < 0 || (size_t)ids[i] >= experts) return -2;
        int32_t slot = lookup[ids[i]];
        if (slot < 0 || (size_t)slot >= slots || used[slot]) return -2;
        used[slot] = 1;
    }
    float g[2048], u[2048], active[2048], result[4096], sum[4096] = {0};
    for (size_t i = 0; i <= top_k; ++i) {
        size_t base = i < top_k ? 0 : 3;
        size_t slot = i < top_k ? (size_t)lookup[ids[i]] : 0;
        for (size_t k = 0; k < 3; ++k) {
            size_t j = base+k;
            const unsigned char *w = weights[j]+slot*stride[j];
            float *target = k == 0 ? g : k == 1 ? u : result;
            size_t in = k == 2 ? inner : width, out = k == 2 ? width : inner;
            if (k == 2) {
                if (clamped_swiglu_rows_checked_f32(g,inner,u,inner,active,inner,inner,10)) return -3;
                if (i < top_k) for (size_t n = 0; n < inner; ++n) active[n] *= routes[i];
            }
            int rc = formats[types[j]].run(k == 2 ? active : hidden,in,w,stride[j],target,out,1,in,out);
            if (rc) return rc;
        }
        for (size_t j = 0; j < width; ++j) sum[j] += result[j];
    }
    if (!ck_checked_finite(sum,width)) return -3;
    memcpy(output,sum,width*sizeof(float));
    return 0;
}
