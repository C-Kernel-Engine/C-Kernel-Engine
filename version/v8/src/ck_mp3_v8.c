/* Bounded MPEG Layer III speech input. No shared mutable decoder state.
 * Indices and equations follow ISO/IEC 11172-3 section 2.4.3 and Annex B. */
#include "audio_bindings.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "ck_mp3_tables.inc"

typedef struct {
    const uint8_t *data;
    int pos, end, bad;
} Bits;

static unsigned take(Bits *b, int width) {
    if (width > b->end - b->pos) { b->bad = 1; return 0; }
    unsigned x = 0;
    while (width-- > 0) {
        int i = b->pos++;
        x = x*2 + ((b->data[i/8] >> (7-i%8)) & 1);
    }
    return x;
}

typedef struct {
    int length, pairs, gain, scale, type, mixed, table[3], sub[3], r1, r2;
    int pre, step, quad, sf[40];
} Granule;

typedef struct {
    float basis[4*36*18], synth[64*32];
    float overlap[2][576], history[2][1024];
    uint8_t reservoir[2048];
    int retained;
} Decoder;

/* Compute the two hybrid filterbank stages in time order. */
static int hybrid(Decoder *d, int ch, const Granule *g, float *x, float *pcm) {
    int long_bands = g->type != 2 ? 32 : g->mixed ? 2 : 0;
    if (long_bands) {
        float filtered[576];
        if (CK_AUDIO_ALIAS_BUTTERFLY(x, filtered, 18*long_bands)) return -1;
        memcpy(x, filtered, 18*long_bands*sizeof(float));
    }
    for (int band = 0; band < 32; ++band) {
        float block[36] = {0};
        float *in = x + 18*band, *tail = d->overlap[ch] + 18*band;
        if (band < long_bands) {
            int type = g->mixed ? 0 : g->type;
            if (CK_AUDIO_FILTERBANK_PROJECT(in, 18, d->basis + type*648, 648, block, 36)) return -1;
        } else {
            for (int w = 0; w < 3; ++w) {
                float input[6], segment[12];
                for (int i = 0; i < 6; ++i) input[i] = in[i*3+w];
                if (CK_AUDIO_FILTERBANK_PROJECT(input, 6, d->basis + 2*648, 72, segment, 12)) return -1;
                float sum[12];
                if (CK_AUDIO_OVERLAP_ADD(block+6+6*w, segment, sum, 12)) return -1;
                memcpy(block+6+6*w, sum, sizeof sum);
            }
        }
        if (CK_AUDIO_OVERLAP_ADD(tail, block, in, 18)) return -1;
        memcpy(tail, block+18, 18*sizeof(float));
    }
    float *v = d->history[ch];
    float bands[576];
    if (CK_AUDIO_FREQUENCY_INVERT(x, bands, 576)) return -1;
    for (int t = 0; t < 18; ++t) {
        memmove(v+64, v, 960*sizeof(float));
        if (CK_AUDIO_FILTERBANK_PROJECT(bands + 32*t, 32, d->synth, 2048, v, 64)) return -1;
        if (CK_AUDIO_POLYPHASE_WINDOW(v, mp_window, pcm+t*32, 1024, 512, 32)) return -1;
    }
    return 0;
}

static const int long_edge[][23] = {
    {0,4,8,12,16,20,24,30,36,44,52,62,74,90,110,134,162,196,238,288,342,418,576},
    {0,4,8,12,16,20,24,30,36,42,50,60,72,88,106,128,156,190,230,276,330,384,576},
    {0,4,8,12,16,20,24,30,36,44,54,66,82,102,126,156,194,240,296,364,448,550,576},
    {0,6,12,18,24,30,36,44,54,66,80,96,116,140,168,200,238,284,336,396,464,522,576},
    {0,6,12,18,24,30,36,44,54,66,80,96,114,136,162,194,232,278,332,394,464,540,576},
    {0,6,12,18,24,30,36,44,54,66,80,96,116,140,168,200,238,284,336,396,464,522,576}
};
static const int short_edge[][14] = {
    {0,4,8,12,16,22,30,40,52,66,84,106,136,192},
    {0,4,8,12,16,22,28,38,50,64,80,100,126,192},
    {0,4,8,12,16,22,30,42,58,78,104,138,180,192},
    {0,4,8,12,18,24,32,42,56,74,100,132,174,192},
    {0,4,8,12,18,26,36,48,62,80,104,136,180,192},
    {0,4,8,12,18,26,36,48,62,80,104,134,174,192}
};

static int side(Bits *b, Granule *g, int rate) {
    g->length = take(b,12);
    g->pairs = take(b,9);
    g->gain = take(b,8);
    g->scale = take(b,rate < 3 ? 4 : 9);
    int split = take(b,1);
    if (split) {
        g->type = take(b,2);
        g->mixed = take(b,1);
        if (!g->type || (g->mixed && g->type != 2)) return -1;
    }
    for (int i = 0; i < 3-split; ++i) {
        g->table[i] = take(b,5);
        if (g->table[i] == 4 || g->table[i] == 14) return -1;
    }
    if (split) {
        for (int i = 0; i < 3; ++i) g->sub[i] = take(b,3);
        g->r1 = rate >= 3 && g->type != 2 ? 54 : 36;
        g->r2 = 576;
    } else {
        int first = take(b,4) + 1;
        int second = first + take(b,3) + 1;
        if (second > 22) return -1;
        g->r1 = long_edge[rate][first];
        g->r2 = long_edge[rate][second];
    }
    g->pre = rate < 3 ? (int)take(b,1) : g->scale >= 500;
    g->step = take(b,1) + 1;
    g->quad = take(b,1);
    return b->bad || g->pairs > 288 ? -1 : 0;
}

static int symbol(Bits *b, int table) {
    if (!table) return 0;
    int node = mp_root[table];
    while (node >= 0) node = mp_tree[2*node + take(b,1)];
    return -1-node;
}

static int signed_value(Bits *b, int value, int table) {
    static const int escape[] = {1,2,3,4,6,8,10,13,4,5,6,7,8,9,11,13};
    if (value == 15 && table >= 16) value += take(b,escape[table-16]);
    return value && take(b,1) ? -value : value;
}

/* MPEG-2 non-intensity scalefactor partitions, long/short/mixed. */
static void low_rate_scales(Bits *b, Granule *g) {
    static const int partitions[3][3][4] = {
        {{6,5,5,5},{9,9,9,9},{6,9,9,9}},
        {{6,5,7,3},{9,9,12,6},{6,9,12,6}},
        {{11,10,0,0},{18,18,0,0},{15,18,0,0}}
    };
    int v = g->scale, group = v < 400 ? 0 : v < 500 ? 1 : 2;
    int width[4] = {0};
    if (!group) {
        width[0] = v/80;
        width[1] = v/16%5;
        width[2] = v/4%4;
        width[3] = v%4;
    } else if (group == 1) {
        v -= 400;
        width[0] = v/20;
        width[1] = v/4%5;
        width[2] = v%4;
    } else {
        width[0] = (v-500)/3;
        width[1] = (v-500)%3;
    }
    const int *sizes = partitions[group][g->type == 2 ? 1+g->mixed : 0];
    int at = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < sizes[i]; ++j)
            g->sf[at++] = take(b,width[i]);
}

static int spectrum(Bits *b, Granule *g, const Granule *previous, int reuse, int rate, float *x) {
    static const int sl1[] = {0,0,0,0,3,1,1,1,2,2,2,3,3,3,4,4};
    static const int sl2[] = {0,1,2,3,0,1,2,3,1,2,3,1,2,3,2,3};
    static const int pre[] = {0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,3,2,0};
    int short_block = g->type == 2;
    int split = short_block ? 18-g->mixed : 11;
    int count = short_block ? 36-g->mixed : 21;
    if (rate >= 3) low_rate_scales(b,g);
    else for (int i = 0; i < count; ++i) {
        int flag = i < 6 ? 8 : i < 11 ? 4 : i < 16 ? 2 : 1;
        if (!short_block && previous && (flag & reuse)) g->sf[i] = previous->sf[i];
        else g->sf[i] = take(b,i < split ? sl1[g->scale] : sl2[g->scale]);
    }
    int values[576] = {0}, k = 0;
    for (; k < 2*g->pairs; k += 2) {
        int table = g->table[k < g->r1 ? 0 : k < g->r2 ? 1 : 2];
        int pair = symbol(b,table);
        values[k] = signed_value(b,pair>>4,table);
        values[k+1] = signed_value(b,pair&15,table);
    }
    if (b->bad) return -1;
    while (k <= 572 && b->pos < b->end) {
        int mask = symbol(b,32+g->quad), v[4];
        for (int i = 0; i < 4; ++i) v[i] = signed_value(b,(mask>>(3-i))&1,0);
        if (b->bad) break; /* incomplete count1 code is stuffing */
        memcpy(values+k,v,sizeof v);
        k += 4;
    }
    int32_t coeff[576], shifts[576];
    int i = 0, sf = 0;
    for (int band = 0; band < (short_block ? (g->mixed ? (rate < 3 ? 8 : 6) : 0) : 22); ++band) {
        int shift = g->gain-210-2*g->step*(g->sf[sf++] + g->pre*pre[band]);
        while (i < long_edge[rate][band+1]) {
            coeff[i] = values[i]; shifts[i] = shift;
            ++i;
        }
    }
    if (short_block) {
        for (int band = g->mixed ? 3 : 0; band < 13; ++band) {
            for (int w = 0; w < 3; ++w) {
                int shift = g->gain-210-8*g->sub[w]-2*g->step*g->sf[sf++];
                for (int j = short_edge[rate][band]; j < short_edge[rate][band+1]; ++j)
                    { coeff[j*3+w] = values[i++]; shifts[j*3+w] = shift; }
            }
        }
    }
    return i == 576 ? CK_AUDIO_POWER_FOUR_THIRDS(coeff, shifts, x, 576) : -1;
}

static unsigned big32(const uint8_t *p) {
    return (uint32_t)p[0]<<24 | (uint32_t)p[1]<<16 | p[2]<<8 | p[3];
}

typedef struct {
    int rate, channels, skip, trim;
    unsigned expected, frames;
    size_t samples;
} Stream;

static int metadata(Stream *s, const uint8_t *p, int length) {
    if (length < 8) return -1;
    unsigned flags = big32(p+4);
    int at = 8;
    if (flags & ~15u) return -1;
    if (flags & 1) {
        if (length < 12) return -1;
        s->expected = big32(p+8);
        at += 4;
    }
    if (flags & 2) at += 4;
    if (flags & 4) at += 100;
    if (flags & 8) at += 4;
    if (length < at) return -1;
    if (length >= at+24 && (!memcmp(p+at,"LAME",4) || !memcmp(p+at,"Lavc",4))) {
        int delay = p[at+21]*16 + (p[at+22]>>4);
        int pad = (p[at+22]&15)*256 + p[at+23];
        if (delay || pad) {
            if (pad < 529) return -1;
            s->skip = delay+529;
            s->trim = pad-529;
        }
    }
    return 0;
}

static int decode_frame(Decoder *d, const uint8_t *p, int length, int rate,
                        int channels, int ms, float *output) {
    Granule g[2][2] = {0};
    int groups = rate < 3 ? 2 : 1;
    int side_bytes = rate < 3 ? (channels == 1 ? 17 : 32) : (channels == 1 ? 9 : 17);
    Bits sideinfo = {p,0,side_bytes*8,0};
    int back = take(&sideinfo,rate < 3 ? 9 : 8);
    if (back > d->retained) return -1;
    take(&sideinfo,rate < 3 ? (channels == 1 ? 5 : 3) : channels);
    int reuse[2] = {0};
    if (rate < 3)
        for (int c = 0; c < channels; ++c) reuse[c] = take(&sideinfo,4);
    for (int t = 0; t < groups; ++t)
        for (int c = 0; c < channels; ++c)
            if (side(&sideinfo,&g[t][c],rate)) return -1;
    int payload = length-side_bytes;
    if (payload < 0 || payload+back > (int)sizeof d->reservoir) return -1;
    memmove(d->reservoir,d->reservoir+d->retained-back,back);
    memcpy(d->reservoir+back,p+side_bytes,payload);
    int cursor = 0;
    for (int t = 0; t < groups; ++t) {
        float x[2][576], pcm[2][576];
        for (int c = 0; c < channels; ++c) {
            Bits b = {d->reservoir,cursor,cursor+g[t][c].length,0};
            if (b.end > 8*(payload+back) ||
                spectrum(&b,&g[t][c],t ? &g[0][c] : NULL,reuse[c],rate,x[c])) return -1;
            cursor = b.end;
        }
        float stereo[2][576];
        if (ms && CK_AUDIO_MID_SIDE(x[0], x[1], stereo[0], stereo[1], 576)) return -1;
        for (int c = 0; c < channels; ++c)
            if (hybrid(d,c,&g[t][c],ms ? stereo[c] : x[c],pcm[c])) return -1;
        if (channels == 1) memcpy(output, pcm[0], sizeof pcm[0]);
        else if (CK_AUDIO_STEREO_MEAN(pcm[0], pcm[1], output, 576)) return -1;
        output += 576;
    }
    int consumed = (cursor+7)/8;
    d->retained = payload+back-consumed;
    memmove(d->reservoir,d->reservoir+consumed,d->retained);
    return 0;
}

/* Scan before allocation. Accept MPEG-1/2 Layer III, mono, stereo or mid/side.
 * Reject unsupported profiles and missing frames instead of resynchronizing. */
static int walk(Stream *s, const uint8_t *p, size_t n, Decoder *d, float *out) {
    static const int kbps[] = {0,32,40,48,56,64,80,96,112,128,160,192,224,256,320,0};
    static const int low[] = {0,8,16,24,32,40,48,56,64,80,96,112,128,144,160,0};
    static const int rates[] = {44100,48000,32000,22050,24000,16000};
    if (n >= 10 && !memcmp(p,"ID3",3)) {
        size_t tag = 0;
        for (int i = 6; i < 10; ++i) {
            if (p[i]&128) return -1;
            tag = tag*128 + p[i];
        }
        tag += 10 + (p[3] == 4 && (p[5]&16) ? 10 : 0);
        if (tag > n) return -1;
        n -= tag;
        p += tag;
    }
    if (n >= 128 && !memcmp(p+n-128,"TAG",3)) n -= 128;
    while (n) {
        if (n < 4 || p[0] != 255 || (p[1] != 251 && p[1] != 243)) return -1;
        int lsf = p[1] == 243;
        int br = (lsf ? low : kbps)[p[2]>>4], rate = (p[2]>>2)&3, mode = p[3]>>6;
        int channels = mode == 3 ? 1 : 2;
        if (!br || rate == 3 || (mode == 1 && (p[3]&16)) || (p[3]&3)) return -1;
        if (lsf) rate += 3;
        int size = (lsf ? 72000 : 144000)*br/rates[rate] + ((p[2]>>1)&1);
        int at = lsf ? (channels == 1 ? 13 : 21) : (channels == 1 ? 21 : 36);
        if (size < at+4 || (size_t)size > n) return -1;
        if (!s->rate) {
            s->rate = rates[rate];
            s->channels = channels;
            if (!memcmp(p+at,"Info",4) || !memcmp(p+at,"Xing",4)) {
                if (metadata(s,p+at,size-at)) return -1;
                p += size;
                n -= size;
                continue;
            }
        }
        if (s->rate != rates[rate] || s->channels != channels ||
            s->samples > SIZE_MAX/sizeof(float)-1152) return -1;
        if (d && decode_frame(d,p+4,size-4,rate,channels,mode == 1 && (p[3]&32),
                              out+s->samples)) return -1;
        s->samples += lsf ? 576 : 1152;
        ++s->frames;
        p += size;
        n -= size;
    }
    if ((s->expected && s->frames != s->expected) || s->samples <= (size_t)(s->skip+s->trim))
        return -1;
    return 0;
}

int ck_mp3_mono(const uint8_t *p, size_t n, unsigned target, unsigned limit,
                float **samples, int *count, int *rate) {
    Stream plan = {0}, live = {0};
    if (!p || !samples || !count || !rate || !target || n > UINT32_MAX || walk(&plan,p,n,NULL,NULL))
        return -1;
    size_t valid = plan.samples-plan.skip-plan.trim;
    if (valid > INT32_MAX || valid* (uint64_t)target > (uint64_t)limit*plan.rate) return -1;
    Decoder *d = calloc(1,sizeof *d);
    float *pcm = malloc(plan.samples*sizeof(float));
    if (!d || !pcm) { free(d); free(pcm); return -1; }
    const int32_t types[4] = {0,1,2,3};
    int rc = CK_AUDIO_HYBRID_BASIS(types, d->basis, d->synth, 4, 2592, 2048);
    if (!rc) rc = walk(&live,p,n,d,pcm);
    free(d);
    if (rc) { free(pcm); return -1; }
    memmove(pcm,pcm+plan.skip,valid*sizeof(float));
    *samples = pcm;
    *count = (int)valid;
    *rate = plan.rate;
    return 0;
}
