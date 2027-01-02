/* Serial transducer adapter. The checked circuits own all signal and model
 * operations. The compiler supplies byte offsets, transitions and token pieces. */
#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "ckernel_audio.h"
#include "ck_rnnt_greedy_v8.c"

typedef struct {
    size_t dst, src, bytes, repeat, stride, constant;
} Transfer;

typedef struct {
    ck_rnnt_entry_fn run;
    size_t size, count, mel, output, ranges, positions;
    const Transfer *moves;
    size_t move_count;
    const int32_t *mask;
    const float *position;
    size_t position_count;
} Step;

#include "schedule.h"

static int weights = -1;

int ck_model_init_with_manifest(const char *path, const char *manifest) {
    struct stat st;
    if (!path || !manifest || weights >= 0) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != (off_t)TOTAL_BYTES) {
        close(fd);
        return -1;
    }
    weights = fd;
    return 0;
}

void ck_model_free(void) {
    if (weights >= 0) close(weights);
    weights = -1;
}

int ck_model_audio_blank_token_id(void) { return BLANK; }
int ck_model_audio_pad_token_id(void) { return BLANK; }

int ck_model_decode_tokens(const int32_t *ids, int count, char *text, int capacity) {
    if (!ids || !text || capacity < 1 || count < 0) return -1;
    int used = 0;
    for (int i = 0; i < count; i++) {
        if (ids[i] < 0 || ids[i] >= VOCAB) return -1;
        const char *piece = pieces[ids[i]];
        if (!i && *piece == ' ') piece++;
        size_t len = strlen(piece);
        if (len >= (size_t)(capacity - used)) return -1;
        memcpy(text + used, piece, len);
        used += (int)len;
    }
    text[used] = 0;
    return used;
}

static int output_rows(const uint8_t *wav, size_t bytes) {
    CKAudioWavInfo info;
    if (!wav || audio_wav_parse_memory(wav, bytes, &info) || info.sample_rate != 16000 ||
        info.channels != 1 || info.bits_per_sample != 16 || info.format_tag != 1 ||
        info.frames < HOP || info.frames > LIMIT) return 0;
    int remaining = info.frames / HOP + 1 - (int)steps[0].count;
    return ROWS * (1 + (remaining > 0 ? (remaining + 8*ROWS - 1)/(8*ROWS) : 0));
}

int ck_model_audio_transcription_output_capacity(const uint8_t *wav, size_t bytes) {
    int rows = output_rows(wav, bytes);
    return rows ? 1 + rows * SYMBOLS : 0;
}

size_t ck_model_audio_transcription_workspace_bytes(const uint8_t *wav, size_t bytes, int capacity) {
    int rows = output_rows(wav, bytes);
    if (!rows || capacity != 1 + rows * SYMBOLS) return 0;
    return 63 + SIZE_emphasis + SIZE_features + sizeof(float)*rows*WIDTH;
}

static int encode(uint8_t **arena, float *features, int frames, float *encoded) {
    size_t index = 0;
    for (int offset = 0; offset < frames; index++) {
        size_t last = sizeof(steps)/sizeof(*steps) - 1;
        const Step *s = &steps[index < last ? index : last];
        uint8_t *current = arena[index % 2], *previous = arena[1 - index % 2];
        for (size_t j = 0; j < s->move_count; j++) {
            const Transfer *m = s->moves + j;
            const uint8_t *src = (m->constant ? current : previous) + m->src;
            for (size_t k = 0; k < m->repeat; k++)
                memcpy(current + m->dst + k*m->bytes, src + k*m->stride, m->bytes);
        }
        size_t take = (size_t)(frames - offset);
        if (take > s->count) take = s->count;
        memset(current + s->mel, 0, sizeof(float)*s->count*BINS);
        memcpy(current + s->mel, features + offset*BINS, sizeof(float)*take*BINS);
        memcpy(current + s->ranges, s->mask, sizeof(int32_t)*4*ROWS);
        memcpy(current + s->positions, s->position, sizeof(float)*s->position_count);
        if (s->run(current, s->size)) return -1;
        memcpy(encoded + index*ROWS*WIDTH, current + s->output, sizeof(float)*ROWS*WIDTH);
        offset += (int)take;
    }
    return 0;
}

int ck_model_transcribe_audio_wav(const uint8_t *wav, size_t bytes, int32_t *events,
                                  int32_t *scratch, int capacity, int *count,
                                  void *workspace, size_t size) {
    size_t need = ck_model_audio_transcription_workspace_bytes(wav, bytes, capacity);
    if (weights < 0 || !need || !workspace || size < need || !count || !events || !scratch) return -1;
    *count = 0;
    uint8_t *pre = (uint8_t *)(((uintptr_t)workspace + 63) & ~(uintptr_t)63);
    uint8_t *front = pre + SIZE_emphasis;
    float *encoded = (float *)(front + SIZE_features);
    memset(pre, 0, SIZE_emphasis + SIZE_features);
    CKAudioWavInfo info;
    int n = audio_wav_decode_memory_pcm16_mono_f32(wav, bytes, (float *)(pre + A_emphasis_pcm), LIMIT, &info);
    if (n < HOP || n != info.frames || RUN_emphasis(pre, SIZE_emphasis)) return -1;
    memcpy(front + A_features_preemphasized, pre + A_emphasis_preemphasized, sizeof(float)*n);
    if (RUN_features(front, SIZE_features)) return -1;
    float *features = (float *)(front + A_features_output);
    memset(features + (n/HOP)*BINS, 0, sizeof(float)*BINS);

    /* Fresh private activation pages per request. Both slots share read-only
     * file pages until written. The saturated transition alternates slots. */
    int rc = -1;
    uint8_t *slots[2] = {MAP_FAILED, MAP_FAILED};
    for (int i = 0; i < 2; i++) {
        slots[i] = mmap(NULL, TOTAL_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE, weights, 0);
        if (slots[i] == MAP_FAILED) goto done;
    }
    if (encode(slots, features, n/HOP+1, encoded)) goto done;
    uint8_t *p = slots[0] + BASE_predictor, *j = slots[0] + BASE_joint;
#define P(port) ((float *)(p + A_predictor_##port))
#define J(port) ((float *)(j + A_joint_##port))
    float *in[] = {P(hidden_in_0), P(hidden_in_1), P(cell_in_0), P(cell_in_1)};
    const float *out[] = {P(hidden_out_0), P(hidden_out_1), P(cell_out_0), P(cell_out_1)};
    ck_rnnt_bindings b = {RUN_predictor, RUN_joint, p, j, SIZE_predictor, SIZE_joint,
        (int32_t *)(p + A_predictor_token), J(acoustic), J(prediction), P(prediction),
        (int32_t *)(j + A_joint_selected), in, out, WIDTH, PWIDTH, VOCAB, 4};
    size_t written = 0;
    rc = ck_rnnt_greedy_decode_v8(&b, encoded, output_rows(wav, bytes), BLANK, SYMBOLS,
                                   events, capacity, scratch, capacity, &written);
    if (!rc) *count = (int)written;
done:
    for (int i = 0; i < 2; i++)
        if (slots[i] != MAP_FAILED) munmap(slots[i], TOTAL_BYTES);
    return rc;
}
