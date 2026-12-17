/* Standalone host calibration. Build with -O3 -march=native -fopenmp -Iinclude.
 * Use taskset plus OMP_NUM_THREADS and OMP_PROC_BIND=true to select cores.
 * Reports a one-pass weight traffic estimate, excluding activation traffic,
 * validation, unpacking and arithmetic. FP8 excludes external block scales. */
#include "ckernel_quant.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static volatile uint64_t sink;

static double read_seconds(const uint64_t *data, size_t count)
{
    uint64_t checksum = 0;
    double start = omp_get_wtime();
#pragma omp parallel for simd schedule(static) reduction(^:checksum)
    for (size_t i = 0; i < count; ++i)
        checksum ^= data[i];
    sink = checksum;
    return omp_get_wtime() - start;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s INPUT_WIDTH OUTPUT_CHANNELS\n", argv[0]);
        return 2;
    }
    char *end;
    unsigned long width = strtoul(argv[1], &end, 10);
    if (*end || !width || width > INT32_MAX) return 2;
    unsigned long channels = strtoul(argv[2], &end, 10);
    if (*end || !channels || channels > INT32_MAX) return 2;
    const size_t bytes = 512u << 20, count = bytes / sizeof(uint64_t);
    uint64_t *data = aligned_alloc(64, bytes);
    if (!data) return 1;
    int threads;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
#pragma omp for schedule(static)
        for (size_t i = 0; i < count; ++i) data[i] = i * UINT64_C(11400714819323198485);
    }
    read_seconds(data, count);
    double times[7];
    for (int i = 0; i < 7; ++i) {
        double t = read_seconds(data, count);
        int j = i;
        while (j && times[j-1] > t) {
            times[j] = times[j-1];
            --j;
        }
        times[j] = t;
    }
    free(data);
    double gbps = bytes / times[3] / 1e9;
    printf("threads=%d width=%lu channels=%lu stream_GB_s=%.3f\n", threads, width, channels, gbps);
    const struct { const char *name; unsigned block, bytes; } formats[] = {
        {"Q4_K", QK_K, sizeof(block_q4_K)}, {"Q5_K", QK_K, sizeof(block_q5_K)},
        {"Q6_K", QK_K, sizeof(block_q6_K)}, {"NVFP4", QK_NVFP4, sizeof(block_nvfp4)},
        {"Q8_0", QK8_0, sizeof(block_q8_0)}, {"FP8_payload", 1, 1},
        {"BF16", 1, 2}, {"INT32", 1, 4}, {"FP32", 1, 4}
    };
    puts("format,row_bytes,matrix_bytes,one_stream_us");
    for (size_t i = 0; i < sizeof(formats)/sizeof(formats[0]); ++i) {
        if (width % formats[i].block) {
            printf("%s,unaligned,,\n", formats[i].name);
            continue;
        }
        uint64_t row = (uint64_t)width / formats[i].block * formats[i].bytes;
        uint64_t total = row * channels;
        printf("%s,%llu,%llu,%.3f\n", formats[i].name, (unsigned long long)row,
               (unsigned long long)total, total / gbps / 1000.0);
    }
}
