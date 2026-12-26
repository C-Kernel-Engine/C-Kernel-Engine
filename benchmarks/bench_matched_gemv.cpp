// Offline single-core kernel diagnostic. Build with make performance-plan-gemv.
// Quantize once outside the timed region. Always report every comparison.
#include "ggml-quants.h"
#include "ggml-cpu.h"
#include "ggml-cpu/quants.h"
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>

using Gemv = void(float *, const void *, const void *, int, int);
using Quant = void(const float *, void *, int);
// Resolve CKE explicitly. Both libraries export quantize_row_q8_0 with
// different integer parameter types, so ordinary link order is ambiguous.
template<typename T>
static T *symbol(void *engine, const char *name) {
    auto fn = reinterpret_cast<T *>(dlsym(engine, name));
    if (!fn) {
        std::fprintf(stderr, "%s\n", dlerror());
        std::exit(2);
    }
    return fn;
}

template<class W, class X>
static bool measure(const char *name, int rows, int k, int block, Gemv *gemv,
                    decltype(&ggml_vec_dot_q8_0_q8_0) dot,
                    void (*weights)(const float *, W *, int64_t),
                    void (*activation)(const float *, X *, int64_t), Quant *ck_quant) {
    std::mt19937 rng(20261226);
    std::vector<float> input(k);
    auto fill = [&]() {
        for (auto &v : input) v = (int(rng() % 65536) - 32768) / 32768.f;
    };
    int blocks = k / block;
    std::vector<W> w(rows * blocks);
    std::vector<X> x(blocks), ck_x(blocks);
    for (int row = 0; row < rows; ++row) {
        fill();
        weights(input.data(), w.data() + row * blocks, k);
    }
    fill();
    activation(input.data(), x.data(), k);
    ck_quant(input.data(), ck_x.data(), k);
    bool packed_equal = !std::memcmp(x.data(), ck_x.data(), x.size() * sizeof(X));
    std::vector<float> out(rows, NAN), ref(rows, NAN);
    auto run = [&](int route) {
        if (!route) gemv(out.data(), w.data(), x.data(), rows, k);
        else for (int r = 0; r < rows; ++r)
            dot(k, &ref[r], 0, w.data() + r * blocks, 0, x.data(), 0, 1);
    };
    run(0);
    run(1);
    std::vector<double> samples[2];
    for (int round = 0; round < 12; ++round) {
        for (int route : {0, 1, 1, 0}) {
            auto start = std::chrono::steady_clock::now();
            for (int repeat = 0; repeat < 8; ++repeat) run(route);
            auto elapsed = std::chrono::steady_clock::now() - start;
            samples[route].push_back(std::chrono::duration<double, std::micro>(elapsed).count()/8);
        }
    }
    int changed = 0;
    double error = 0;
    for (int i = 0; i < rows; ++i) {
        if (!std::isfinite(out[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "Nonfinite %s row %d\n", name, i);
            std::exit(2);
        }
        changed += std::memcmp(&out[i], &ref[i], sizeof(float)) != 0;
        error = std::max(error, std::abs(double(out[i]) - ref[i]));
    }
    auto median = [](auto v) {
        std::sort(v.begin(), v.end());
        return (v[11] + v[12]) / 2;
    };
    std::printf("{\"kernel\":\"%s\",\"rows\":%d,\"width\":%d,\"weight_bytes\":%zu,\"activation_exact\":%s,"
                "\"cke_us\":%.3f,\"ggml_us\":%.3f,\"changed\":%d,\"max_abs\":%.9g",
                name, rows, k, w.size() * sizeof(W), packed_equal ? "true" : "false",
                median(samples[0]), median(samples[1]), changed, error);
    for (int i : {0, 1}) {
        std::printf(",\"%s_samples_us\":[", i ? "ggml" : "cke");
        for (size_t j = 0; j < samples[i].size(); ++j)
            std::printf("%s%.3f", j ? "," : "", samples[i][j]);
        std::printf("]");
    }
    std::puts("}");
    return packed_equal && changed == 0;
}


int main(int argc, char **argv) {
    if (argc != 2) return 2;
    void *engine = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!engine) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    auto q80 = symbol<Quant>(engine, "quantize_row_q8_0");
    auto q8k = symbol<Quant>(engine, "quantize_row_q8_k");
    auto gemv = [engine](const char *name) { return symbol<Gemv>(engine, name); };
    ggml_cpu_init();
    bool exact = true;
    exact &= measure("q5_0_q8_0", 2560, 640, 32, gemv("gemv_q5_0_q8_0"), ggml_vec_dot_q5_0_q8_0,
                     quantize_row_q5_0_ref, quantize_row_q8_0_ref, q80);
    for (auto fn : {gemv("gemv_q8_0_q8_0"), gemv("gemv_q8_0_q8_0_x4")})
        exact &= measure(fn == gemv("gemv_q8_0_q8_0") ? "q8_0_q8_0" : "q8_0_q8_0_x4",
                         2560, 640, 32, fn, ggml_vec_dot_q8_0_q8_0,
                         quantize_row_q8_0_ref, quantize_row_q8_0_ref, q80);
    for (auto fn : {gemv("gemv_q4_k_q8_k"), gemv("gemv_q4_k_q8_k_avx2")})
        exact &= measure(fn == gemv("gemv_q4_k_q8_k") ? "q4_k_q8_k" : "q4_k_q8_k_avx2",
                         640, 2560, 256, fn, ggml_vec_dot_q4_K_q8_K,
                         quantize_row_q4_K_ref, quantize_row_q8_K_ref, q8k);
    exact &= measure("q5_k_q8_k", 640, 2560, 256, gemv("gemv_q5_k_q8_k"), ggml_vec_dot_q5_K_q8_K,
                     quantize_row_q5_K_ref, quantize_row_q8_K_ref, q8k);
    exact &= measure("q6_k_q8_k", 640, 2560, 256, gemv("gemv_q6_k_q8_k"), ggml_vec_dot_q6_K_q8_K,
                     quantize_row_q6_K_ref, quantize_row_q8_K_ref, q8k);
    return exact ? 0 : 1;
}
