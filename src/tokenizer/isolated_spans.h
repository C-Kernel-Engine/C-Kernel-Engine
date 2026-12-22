/* Apply ordered isolated splits to scalar ranges from a pinned byte BPE tokenizer.
 * Store each boundary once. Later passes may subdivide an earlier span. */
#include "case_spans.h"
#include "session_ranges.h"

static unsigned in_ranges(unsigned cp, const uint32_t (*ranges)[2], size_t count) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < ranges[mid][0])
            hi = mid;
        else if (cp > ranges[mid][1])
            lo = mid + 1;
        else
            return 1;
    }
    return 0;
}
#define IN_SET(cp, ranges) in_ranges(cp, ranges, sizeof(ranges) / sizeof(*(ranges)))

static int encode_isolated(CKTrueBPE *bpe, const char *text, int len, int32_t *out, int cap) {
    enum { LETTER_SET = 1, SYMBOL_SET = 2, SCRIPT_SET = 4, WHITE = 8, DIGIT = 16 };
    if (len <= 0 || len > 1048576)
        return -1;
    int32_t *ends = malloc((size_t)len * sizeof(*ends));
    uint8_t *flags = malloc((size_t)len), *cuts = calloc((size_t)len + 1, 1);
    int n = 0, result = -1;
    if (!ends || !flags || !cuts)
        goto done;
    for (int pos = 0; pos < len;) {
        int cp, k;
        if (decode_utf8_scalar((const unsigned char *)text + pos, len - pos, &cp, &k) || cp <= 0 ||
            cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff) || (k == 2 && cp < 128) ||
            (k == 3 && cp < 2048) || (k == 4 && cp < 65536))
            goto done;
        unsigned type = split_class(cp);
        flags[n] = IN_SET(cp, letters) * LETTER_SET | IN_SET(cp, symbols) * SYMBOL_SET |
                   IN_SET(cp, scripts) * SCRIPT_SET | ((type & SPACE) ? WHITE : 0) |
                   ((type & NUMBER) ? DIGIT : 0);
        if (type & NL)
            cuts[n] = cuts[n + 1] = 1;
        pos += k;
        ends[n++] = pos;
    }
    cuts[n] = 1;
    for (int pass = 0; pass < 5; pass++) {
        for (int i = 0; i < n;) {
            int stop = i + 1;
            while (!cuts[stop])
                stop++;
            if (pass == 2) {
                int j = stop;
                while (j > i && (flags[j - 1] & WHITE))
                    j--;
                cuts[j] = 1;
            } else {
                unsigned mask = pass == 0   ? LETTER_SET
                                : pass == 1 ? SYMBOL_SET
                                : pass == 3 ? SCRIPT_SET
                                            : DIGIT;
                for (int j = i; j < stop;) {
                    int at = j;
                    if (pass < 2 && (flags[j] & WHITE) && j + 1 < stop && (flags[j + 1] & mask))
                        j++;
                    if (flags[j] & mask) {
                        cuts[at] = 1;
                        do {
                            j++;
                        } while (pass != 4 && j < stop && (flags[j] & mask));
                        cuts[j] = 1;
                    } else
                        j++;
                }
            }
            i = stop;
        }
    }
    int total = 0;
    for (int j = 1; j <= n; j++)
        if (cuts[j])
            ends[total++] = ends[j - 1];
    result = ck_true_bpe_encode_byte_spans(bpe, text, len, ends, total, out, cap);
done:
    free(ends);
    free(flags);
    free(cuts);
    return result;
}
#undef IN_SET
