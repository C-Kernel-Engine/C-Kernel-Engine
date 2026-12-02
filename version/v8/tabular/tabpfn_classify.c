/* Native frontend for a bounded TabPFN v1 circuit. Input is whitespace-separated:
 * feature count, class count, training rows (label then features), query rows. */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int ck_tabpfn_v1(uint8_t *, size_t);
enum { ROWS = TRAIN + QUERIES, WIDTH = 100 };

static int classify(uint8_t *arena, FILE *table, int raw_logits)
{
    int features, classes;
    if (fscanf(table, "%d%d", &features, &classes) != 2 || features < 1 || features > WIDTH ||
        classes < 2 || classes > 10) return 1;
    float (*x)[WIDTH] = (void *)(arena + INPUT_OFFSET);
    float (*labels)[2] = (void *)(arena + LABEL_OFFSET);
    unsigned seen = 0;
    for (int r = 0; r < ROWS; ++r) {
        labels[r][0] = labels[r][1] = 0;
        if (r < TRAIN) {
            int label;
            if (fscanf(table, "%d", &label) != 1 || label < 0 || label >= classes) return 1;
            labels[r][0] = (float)label;
            labels[r][1] = 1;
            seen |= 1u << label;
        }
        for (int j = 0; j < features; ++j)
            if (fscanf(table, "%f", &x[r][j]) != 1 || !isfinite(x[r][j])) return 1;
    }
    int ch;
    while ((ch = fgetc(table)) != EOF) if (!isspace(ch)) return 1;
    if (seen != (1u << classes) - 1u) return 1;

    int kept = 0;
    for (int j = 0; j < features; ++j) {
        double sum = 0, sq = 0;
        for (int r = 0; r < TRAIN; ++r) sum += x[r][j];
        double mean = sum / TRAIN;
        for (int r = 0; r < TRAIN; ++r) sq += pow(x[r][j] - mean, 2);
        if (sq == 0) continue;
        double scale = sqrt(sq / (TRAIN - 1)) + 1e-6;
        for (int r = 0; r < ROWS; ++r)
            x[r][kept] = fmin(100, fmax(-100, (x[r][j] - mean) / scale));
        /* Reference's two-pass four-sigma bounds, fitted on training rows. */
        double lo = -INFINITY, hi = INFINITY;
        for (int pass = 0; pass < 2; ++pass) {
            sum = sq = 0;
            int n = 0;
            for (int r = 0; r < TRAIN; ++r) {
                double v = x[r][kept];
                if (v >= lo && v <= hi) { sum += v; ++n; }
            }
            if (n < 2) return 1;
            mean = sum / n;
            for (int r = 0; r < TRAIN; ++r) {
                double v = x[r][kept];
                if (v >= lo && v <= hi) sq += (v - mean) * (v - mean);
            }
            scale = 4 * sqrt(sq / (n - 1));
            lo = mean - scale;
            hi = mean + scale;
        }
        for (int r = 0; r < ROWS; ++r) {
            double v = x[r][kept];
            v = fmax(v, lo - log1p(fabs(v)));
            x[r][kept] = fmin(v, hi + log1p(fabs(v)));
        }
        ++kept;
    }
    if (!kept) return 1;
    for (int r = 0; r < ROWS; ++r) {
        for (int j = 0; j < kept; ++j) x[r][j] *= (float)WIDTH / kept;
        memset(&x[r][kept], 0, sizeof(float) * (WIDTH - kept));
    }
    if (ck_tabpfn_v1(arena, ARENA_BYTES)) return 1;
    float (*logits)[10] = (void *)(arena + OUTPUT_OFFSET);
    for (int r = TRAIN; r < ROWS; ++r) {
        if (raw_logits) {
            for (int j = 0; j < 10; ++j) printf("%.9g%c", logits[r][j], j==9 ? '\n' : ' ');
            continue;
        }
        float peak = logits[r][0];
        double total = 0, probs[10];
        for (int j = 1; j < classes; ++j) peak = fmaxf(peak, logits[r][j]);
        for (int j = 0; j < classes; ++j) {
            probs[j] = exp((logits[r][j] - peak) / 0.8);
            total += probs[j];
        }
        for (int j = 0; j < classes; ++j)
            printf("%.9g%c", probs[j] / total, j+1 == classes ? '\n' : ' ');
    }
    return 0;
}

int main(int argc, char **argv)
{
    int raw_logits = argc > 1 && strcmp(argv[1], "--logits") == 0;
    if (raw_logits) { --argc; ++argv; }
    if (argc < 2) { fprintf(stderr, "usage: classify [--logits] weights.arena [table.txt ...] (default stdin)\n"); return 2; }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror(argv[1]); return 1; }
    uint8_t *arena = aligned_alloc(64, ((size_t)ARENA_BYTES + 63) / 64 * 64);
    int rc = 1;
    if (arena && fread(arena, 1, ARENA_BYTES, fp) == ARENA_BYTES && fgetc(fp) == EOF) {
        for (int i = 2; i < argc || (i == 2 && argc == 2); ++i) {
            FILE *table = argc == 2 ? stdin : fopen(argv[i], "r");
            if (!table) { perror(argv[i]); rc = 1; break; }
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            rc = classify(arena, table, raw_logits);
            clock_gettime(CLOCK_MONOTONIC, &end);
            if (!rc && getenv("CK_TABPFN_TIMING"))
                fprintf(stderr, "request_ms %.3f\n", 1000.0*(end.tv_sec-start.tv_sec) +
                        (end.tv_nsec-start.tv_nsec)/1e6);
            if (table != stdin) fclose(table);
            if (rc) break;
        }
    }
    if (rc) fprintf(stderr, "invalid arena, table or generated execution failure\n");
    free(arena);
    fclose(fp);
    return rc;
}
