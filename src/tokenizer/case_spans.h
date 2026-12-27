#ifndef CK_CASE_SPANS_H
#define CK_CASE_SPANS_H
#include <stdint.h>
#include <stdlib.h>
/* Original UTF-8 boundaries for the case-sensitive Split + ByteLevel policy.
 * Upper and lower overlap for modifier/other letters and combining marks. */
enum { UP = 1, LOW = 2, MARK = 4, NUMBER = 8, SPACE = 16, NL = 32, SLASH = 64, BLANK = 128 };

static unsigned char split_class_raw(int cp) {
    static const struct {
        int last;
        unsigned char type;
    } ranges[] = {
#include "bpe_unicode.inc"
    };
    if (cp == '\r' || cp == '\n')
        return SPACE | NL;
    if (cp == ' ')
        return SPACE | BLANK;
    if (cp == '/')
        return SLASH;
    size_t lo = 0, hi = sizeof(ranges) / sizeof(*ranges) - 1;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp > ranges[mid].last)
            lo = mid + 1;
        else
            hi = mid;
    }
    return ranges[lo].type;
}

static unsigned char split_class(int cp) {
    unsigned char type = split_class_raw(cp);
    return type == 32 ? 0 : type;
}

static int split_word(const unsigned char *c, int i, int n, int require_lower) {
    int j = i, last_lower = i;
    while (j < n && (c[j] & UP)) {
        if (c[j] & LOW)
            last_lower = j + 1;
        ++j;
    }
    if (!require_lower && j == i)
        return i;
    if (require_lower && (j == n || !(c[j] & LOW)))
        return last_lower;
    while (j < n && (c[j] & LOW))
        ++j;
    return j;
}

static int split_next(const unsigned char *c, int i, int n) {
    int prefix = (c[i] & MARK) || !(c[i] & (NL | UP | LOW | NUMBER));
    /* Preserve alternation order and backtracking of the optional prefix. */
    for (int lower = 1; lower >= 0; --lower) {
        for (int p = prefix; p >= 0; --p) {
            int end = split_word(c, i + p, n, lower);
            if (end > i + p)
                return end;
        }
    }
    if (c[i] & NUMBER)
        return i + 1;
    int start = i + !!(c[i] & BLANK), j = start;
    while (j < n && ((c[j] & MARK) || !(c[j] & (SPACE | NUMBER | UP | LOW))))
        ++j;
    if (j > start) {
        while (j < n && (c[j] & (NL | SLASH)))
            ++j;
        return j;
    }
    int last_nl = i;
    j = i;
    while (j < n && (c[j] & SPACE)) {
        if (c[j] & NL)
            last_nl = j + 1;
        ++j;
    }
    if (last_nl > i)
        return last_nl;
    return j < n && j > i + 1 ? j - 1 : j;
}

static int decode_utf8_scalar(const unsigned char *s, int len, int *out_cp, int *out_used) {
    if (!s || len <= 0 || !out_cp || !out_used)
        return -1;
    unsigned char c0 = s[0];
    if ((c0 & 0x80) == 0) {
        *out_cp = (int)c0;
        *out_used = 1;
        return 0;
    }
    if ((c0 & 0xE0) == 0xC0) {
        if (len < 2)
            return -1;
        if ((s[1] & 0xC0) != 0x80)
            return -1;
        *out_cp = ((int)(c0 & 0x1F) << 6) | (int)(s[1] & 0x3F);
        *out_used = 2;
        return 0;
    }
    if ((c0 & 0xF0) == 0xE0) {
        if (len < 3)
            return -1;
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80)
            return -1;
        *out_cp = ((int)(c0 & 0x0F) << 12) | ((int)(s[1] & 0x3F) << 6) | (int)(s[2] & 0x3F);
        *out_used = 3;
        return 0;
    }
    if ((c0 & 0xF8) == 0xF0) {
        if (len < 4)
            return -1;
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80)
            return -1;
        *out_cp = ((int)(c0 & 0x07) << 18) | ((int)(s[1] & 0x3F) << 12) | ((int)(s[2] & 0x3F) << 6) |
                  (int)(s[3] & 0x3F);
        *out_used = 4;
        return 0;
    }
    return -1;
}

enum { CK_NUM_SINGLE, CK_NUM_RIGHT_TRIPLES, CK_NUM_LEFT_TRIPLES, CK_NUM_O200K, CK_NUM_CL100K, CK_NUM_CJK_TRIPLES };

static int ck_contraction(const char *text, int at, int len) {
    if (len - at >= 2 && text[at] == 39) {
        int a = text[at + 1] | 32;
        int b = len - at >= 3 ? text[at + 2] | 32 : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd')
            return 2;
        else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
            return 3;
    }
    return 0;
}

/* Three successive isolated splits: numbers, CJK ranges, then words and
 * punctuation. The third split must never attach across the first two. */
/* Reuse the byte flags within this policy only. NL alone denotes a raw
 * punctuation or symbol class. Newlines always carry SPACE as well. */
enum { CJK_RUN = 1, LETTER = 2, COMBINING = 4, SYMBOL = 64, CJK_ASCII = 128 };
static unsigned char cjk_class(int cp) {
    if ((cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x30ff)) return CJK_RUN;
    unsigned char type = split_class_raw(cp);
    if (type == 32 || type == SLASH) return SYMBOL | (cp < 128 ? CJK_ASCII : 0);
    if (type & MARK) return COMBINING;
    if (type & (UP | LOW)) return LETTER | (cp < 128 ? CJK_ASCII : 0);
    return type;
}

static int cjk_next(const unsigned char *c, int i, int n) {
    int j = i;
    if (c[i] == CJK_RUN) {
        while (j < n && c[j] == CJK_RUN) ++j;
        return j;
    }
    if (c[i] == NUMBER) {
        while (j < n && j-i < 3 && c[j] == NUMBER) ++j;
        return j;
    }
    if (c[i] == (CJK_ASCII | SYMBOL)) {
        ++j;
        while (j < n && c[j] == (CJK_ASCII | LETTER)) ++j;
        if (j > i+1) return j;
    }
    j = i;
    if (!(c[i] & (NL | LETTER | SYMBOL)) && i+1 < n &&
        (c[i+1] & (LETTER | COMBINING))) ++j;
    if (c[j] & (LETTER | COMBINING)) {
        while (j < n && (c[j] & (LETTER | COMBINING))) ++j;
        return j;
    }
    j = i + (c[i] == (SPACE | BLANK));
    if (j < n && (c[j] & SYMBOL)) {
        while (j < n && (c[j] & SYMBOL)) ++j;
        while (j < n && (c[j] & NL)) ++j;
        return j;
    }
    if (c[i] & SPACE) {
        int last_nl = i;
        j = i;
        while (j < n && (c[j] & SPACE)) {
            if (c[j] & NL) last_nl = j+1;
            ++j;
        }
        if (last_nl > i) return last_nl;
        if (j < n && j > i+1 && c[j] != CJK_RUN && c[j] != NUMBER) return j-1;
        return j;
    }
    /* Unmatched controls stay in a gap between regex matches. */
    j = i+1;
    while (j < n && !c[j] && (j+1 == n || !(c[j+1] & (LETTER | COMBINING)))) ++j;
    return j;
}

static inline int ck_case_spans(const char *text, int len, int32_t *ends, int group_numbers) {
    if ((size_t)len > SIZE_MAX / sizeof(int32_t))
        return -1;
    unsigned char *classes = malloc((size_t)len);
    int result = -1, n = 0, count = 0;
    if (!classes || !ends)
        goto done;
    for (int pos = 0; pos < len;) {
        int cp, width;
        if (decode_utf8_scalar((const unsigned char *)text + pos, len - pos, &cp, &width) || !cp ||
            cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff) || (width == 2 && cp < 128) ||
            (width == 3 && cp < 2048) || (width == 4 && cp < 65536))
            goto done;
        classes[n] = group_numbers == CK_NUM_CJK_TRIPLES ? cjk_class(cp) : split_class(cp);
        /* cl100k uses letter runs without case boundaries. Combining marks
         * are nonletters, and a slash cannot extend a newline suffix. */
        if (group_numbers == CK_NUM_CL100K) {
            if (classes[n] & (MARK | SLASH))
                classes[n] = 0;
            else if (classes[n] & (UP | LOW))
                classes[n] = LOW;
        }
        pos += width;
        ends[n++] = pos;
    }
    for (int i = 0; i < n;) {
        if (group_numbers == CK_NUM_CJK_TRIPLES) {
            i = cjk_next(classes, i, n);
            ends[count++] = ends[i-1];
            continue;
        }
        /* A greedy Unicode number{1,3} starts at the left edge. Tekken
         * instead aligns its groups to the right edge of the entire run. */
        if ((group_numbers == CK_NUM_CL100K || group_numbers == CK_NUM_LEFT_TRIPLES || group_numbers == CK_NUM_O200K) && (classes[i] & NUMBER)) {
            int start = i++;
            while (i < n && i - start < 3 && (classes[i] & NUMBER))
                ++i;
            ends[count++] = ends[i - 1];
            continue;
        }
        if (group_numbers == CK_NUM_RIGHT_TRIPLES && (classes[i] & NUMBER)) {
            int stop = i + 1;
            while (stop < n && (classes[stop] & NUMBER))
                ++stop;
            /* Tekken groups numeric runs in threes from the right. */
            i += 1 + (stop - i - 1) % 3;
            for (;;) {
                ends[count++] = ends[i - 1];
                if (i == stop)
                    break;
                i += 3;
            }
            continue;
        }
        int suffix = group_numbers == CK_NUM_CL100K ? ck_contraction(text, i ? ends[i-1] : 0, len) : 0;
        int next = suffix ? i + suffix : split_next(classes, i, n);
        if (next <= i)
            goto done;
        /* o200k attaches an optional case-insensitive contraction to a word.
         * The suffix characters are ASCII, so byte and scalar counts agree. */
        if (group_numbers == CK_NUM_O200K && (classes[next - 1] & (UP | LOW))) {
            int at = ends[next - 1];
            next += ck_contraction(text, at, len);
        }
        ends[count++] = ends[next - 1];
        i = next;
    }
    result = count;
done:
    free(classes);
    return result;
}
#endif
