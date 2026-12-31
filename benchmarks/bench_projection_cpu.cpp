// Single-thread FP32 input projection. One byte on stdin requests one execution.
// Return elapsed nanoseconds and the full FP32 output, outside the timed region.
#include <chrono>
#include <fcntl.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
#ifdef CK_BENCH_CKE
#include <dlfcn.h>
#ifdef CK_BENCH_Q8_BLOCK16
#include "../src/kernels/q8_block16.h"
#endif
#else
#ifndef CK_BENCH_IK
#include "ggml-cpu.h"
#endif
#include "ggml.h"
#endif

// The 's' protocol samples only the single compute thread. Keep pipe
// transfers outside the scheduler window as well as the latency timer.
static bool counters(int fd, uint64_t out[4]) {
    char buf[128];
    timespec ts;
    rusage usage;
    if (fd < 0 || clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) ||
        getrusage(RUSAGE_THREAD, &usage)) return false;
    ssize_t count = pread(fd, buf, sizeof(buf)-1, 0);
    if (count <= 0) return false;
    buf[count] = 0;
    unsigned long long cpu, wait;
    if (sscanf(buf, "%llu %llu", &cpu, &wait) != 2) return false;
    out[0] = uint64_t(ts.tv_sec)*1000000000 + ts.tv_nsec;
    out[1] = wait;
    out[2] = usage.ru_nvcsw;
    out[3] = usage.ru_nivcsw;
    return true;
}

static bool load(const char *path, void *dst, size_t size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    bool ok = fread(dst, 1, size, fp) == size && fgetc(fp) == EOF;
    fclose(fp);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 9) return 2;
    int m = atoi(argv[1]), n = atoi(argv[2]), k = atoi(argv[3]), format = atoi(argv[4]);
    if (m <= 0 || m > 512 || n <= 0 || n > 16384 || k <= 0 || k > 8192 ||
        k % 256 || format < 0 || format >= 8) return 2;
    const size_t bytes = strtoull(argv[5], nullptr, 10);
    const size_t outputs = size_t(m)*n;
#ifdef CK_BENCH_CKE
    const int sizes[] = {1024, 512, 512, 272, 176, 144, 176, 210};
    if (bytes != size_t(n)*(k/256)*sizes[format]) return 2;
    const char *names[] = {"gemm_nt_f32_llama_production", "gemm_nt_f16", "gemm_nt_bf16",
        "gemm_nt_q8_0_q8_0", "gemm_nt_q5_0_q8_0", "gemm_nt_q4_k_q8_k",
        "gemm_nt_q5_k_q8_k", "gemm_nt_q6_k_q8_k"};
#ifdef CK_BENCH_Q4_SERIAL_PANEL
    // Bind the dispatch choice to the adapter fingerprint recorded in SQLite.
    // Build with 0 for the existing serial route or 1 for the panel candidate.
    static_assert(CK_BENCH_Q4_SERIAL_PANEL == 0 || CK_BENCH_Q4_SERIAL_PANEL == 1);
    if (format != 5 || m < 16 || m > 128 || m % 4 || n % 16) return 2;
    names[5] = "gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch";
    if (setenv("CK_ENABLE_Q4K_SERIAL_PANEL16", CK_BENCH_Q4_SERIAL_PANEL ? "1" : "0", 1) ||
        setenv("CK_ENABLE_Q8K_VECTOR_PACK", CK_BENCH_Q4_SERIAL_PANEL ? "1" : "0", 1) ||
        setenv("CK_DEBUG_Q8K_REF", "0", 1) ||
        setenv("CK_DISABLE_Q4K_AVX512_X16_PREFILL", "0", 1) ||
        setenv("CK_ENABLE_Q4K_Q8K_VNNI_FAST", "1", 1)) return 2;
#endif
    void *lib = dlopen(argv[8], RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 3;
#if defined(CK_BENCH_Q4_SERIAL_PANEL) && CK_BENCH_Q4_SERIAL_PANEL
    if (!dlsym(lib, "ck_q4_serial16")) return 3;
#endif
    using Gemm = void (*)(const void *, const void *, const float *, float *, int, int, int);
    using Pack = void (*)(const float *, void *, int);
    auto gemm = reinterpret_cast<Gemm>(dlsym(lib, names[format]));
#ifdef CK_BENCH_Q8_BLOCK16
    if (format != 3 || m % 8 || n % 16 || k > 2048) return 2;
    gemm = [](const void *a, const void *w, const float *bias, float *c, int m, int n, int k) {
        if (!ck_q8_block16(a, w, bias, c, m, n, k)) std::abort();
    };
#endif
    auto pack = reinterpret_cast<Pack>(dlsym(lib, format < 5 ? "quantize_row_q8_0" : "quantize_row_q8_k"));
    if (!gemm || !pack) return 3;
    const int stride = (k/256)*(format < 5 ? 272 : 292);
    std::vector<uint8_t> packed(m*stride), weights(bytes);
    std::vector<float> input(m*k), result(outputs);
    float *out = result.data();
    if (!load(argv[6], input.data(), input.size()*4) || !load(argv[7], weights.data(), bytes)) return 4;
#else
#ifndef CK_BENCH_IK
    ggml_cpu_init();
#endif
    const ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0,
        GGML_TYPE_Q5_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K};
    if (bytes != ggml_row_size(types[format], k)*n) return 2;
    ggml_context *ctx = ggml_init({bytes + (size_t(m)*k + outputs)*4 + 16*1024*1024, nullptr, false});
    if (!ctx) return 3;
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    auto *w = ggml_new_tensor_2d(ctx, types[format], k, n);
    if (!load(argv[6], x->data, ggml_nbytes(x)) || !load(argv[7], w->data, bytes)) return 4;
    auto *y = ggml_mul_mat(ctx, w, x);
    if (!ggml_is_contiguous(y) || ggml_nbytes(y) != outputs*4) return 5;
    auto *out = static_cast<float *>(y->data);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
#ifdef CK_BENCH_IK
    auto plan = ggml_graph_plan(graph, 1);
#else
    auto plan = ggml_graph_plan(graph, 1, nullptr);
#endif
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
#endif
    int fd = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
    int op;
    while ((op = getchar()) == 'r' || op == 's') {
        memset(out, 0xff, outputs*4);
        uint64_t before[4], delta[4] = {};
        bool valid = op == 's' && counters(fd, before);
        auto start = std::chrono::steady_clock::now();
#ifdef CK_BENCH_CKE
        const void *a = input.data();
        if (format >= 3) {
            for (int i = 0; i < m; ++i) pack(input.data()+i*k, packed.data()+i*stride, k);
            a = packed.data();
        }
        gemm(a, weights.data(), nullptr, out, m, n, k);
#else
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) return 6;
#endif
        auto elapsed = std::chrono::steady_clock::now() - start;
        uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        if (op == 's') {
            valid = valid && counters(fd, delta);
            for (int i = 0; valid && i < 4; ++i) {
                valid = delta[i] >= before[i];
                delta[i] -= before[i];
            }
            if (!valid) memset(delta, 0, sizeof(delta));
            if (fwrite(delta, sizeof(delta), 1, stdout) != 1) return 7;
        }
        if (fwrite(&ns, sizeof(ns), 1, stdout) != 1 ||
            fwrite(out, sizeof(float), outputs, stdout) != outputs || fflush(stdout)) return 7;
    }
    if (fd >= 0) close(fd);
#ifndef CK_BENCH_CKE
    ggml_free(ctx);
#endif
}
