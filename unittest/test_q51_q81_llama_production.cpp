// Authoritative Q5_1 x Q8_1 parity against llama.cpp's production CPU graph.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__AVX__) && defined(__linux__)
#include <dlfcn.h>
#include <random>
#endif

extern "C" void gemm_nt_q5_1_q8_1_parallel_dispatch(
        const float *, const void *, const float *, float *, int, int, int);

extern "C" void quantize_row_q8_1(const float *, void *, int);
extern "C" const char *ck_quantize_row_q8_1_provider_name();

namespace {

// Both shared libraries export quantize_row_q8_1. An independent byte
// expectation catches symbol interposition that could mask graph drift.
static bool activation_boundaries() {
#if defined(__AVX__)
    float x[3 * QK8_1] = {127.f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f};
    x[QK8_1] = 22.62676239013672f;
    x[QK8_1 + 1] = 6.146639823913574f;
    x[QK8_1 + 2] = -16.123794555664062f;
    block_q8_1 got[3] = {};
    quantize_row_q8_1(x, got, 3 * QK8_1);
    const int8_t expected[3][QK8_1] = {
        {127, 0, 0, 2, -2, 2, -2}, {127, 34, -90}, {}};
    const float scales[] = {1.f, x[QK8_1] / 127.f, 0.f};
    for (int b = 0; b < 3; ++b) {
        int sum = 0;
        for (int lane = 0; lane < QK8_1; ++lane) {
            sum += expected[b][lane];
            if (got[b].qs[lane] != expected[b][lane]) {
                std::fprintf(stderr, "Q8_1 %s block %d lane %d got %d expected %d\n",
                    ck_quantize_row_q8_1_provider_name(), b, lane, got[b].qs[lane], expected[b][lane]);
                return false;
            }
        }
        if (got[b].d != ggml_fp32_to_fp16(scales[b]) ||
            got[b].s != ggml_fp32_to_fp16(scales[b] * sum)) {
            std::fprintf(stderr, "Q8_1 scale or scaled sum mismatch at block %d\n", b);
            return false;
        }
    }
#endif
    return true;
}


struct case_spec { const char * name; int m; int n; int k; };

// Resolve GGML from its own shared object. Linking against a symbol with
// the same name in both libraries can otherwise compare CKE to itself.
static bool activation_sweep() {
#if defined(__AVX__) && defined(__linux__)
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void *>(ggml_cpu_init), &info)) return false;
    void *handle = dlopen(info.dli_fname, RTLD_NOW | RTLD_LOCAL);
    if (!handle) return false;
    using pack_fn = void (*)(const float *, void *, int64_t);
    auto oracle = reinterpret_cast<pack_fn>(dlsym(handle, "quantize_row_q8_1"));
    if (!oracle || reinterpret_cast<void *>(oracle) == reinterpret_cast<void *>(quantize_row_q8_1)) {
        std::fprintf(stderr, "Q8_1 independent GGML provider unavailable in %s\n", info.dli_fname);
        dlclose(handle);
        return false;
    }
    std::mt19937 rng(0x8151);
    constexpr int blocks = 4096;
    std::vector<float> input(blocks * QK8_1);
    for (int b = 0; b < blocks; ++b) {
        float *x = input.data() + b * QK8_1;
        const float scale = std::ldexp(1.0f, (b % 19) - 13);
        for (int i = 0; i < QK8_1; ++i) {
            const int v = static_cast<int>(rng() % 254) - 127;
            x[i] = (b % 2 ? v + 0.5f : v + (rng() % 1024) / 1024.f) * scale;
        }
        if (b % 2) x[b % QK8_1] = 127.f * scale;
    }
    std::vector<block_q8_1> ck(blocks), ref(blocks);
    oracle(input.data(), ref.data(), input.size());
    quantize_row_q8_1(input.data(), ck.data(), static_cast<int>(input.size()));
    dlclose(handle);
    int bad = 0;
    for (int b = 0; b < blocks; ++b) {
        if (std::memcmp(&ck[b], &ref[b], sizeof(ck[b])) == 0) continue;
        if (bad++ == 0) {
            const auto *a = reinterpret_cast<const unsigned char *>(&ck[b]);
            const auto *z = reinterpret_cast<const unsigned char *>(&ref[b]);
            size_t j = 0;
            while (a[j] == z[j]) ++j;
            std::fprintf(stderr, "Q8_1 block=%d field=%s byte=%zu CKE=%u GGML=%u\n",
                    b, j < 2 ? "scale" : j < 4 ? "scaled_sum" : "quants", j, a[j], z[j]);
        }
    }
    std::printf("Q8_1 independent pack: %d/%d mismatched blocks\n", bad, blocks);
    return bad == 0;
#else
    std::puts("Q8_1 independent AVX packing sweep [SKIP: requires Linux AVX]");
    return true;
#endif
}

static float fixture(int row, int col, float scale, float phase) {
    const float r = static_cast<float>(row);
    const float c = static_cast<float>(col);
    return std::sin(c * 0.017f + r * 0.071f + phase) * scale
         + std::cos(c * 0.0031f - r * 0.013f + phase * 0.5f) * scale * 0.37f;
}

static bool llama_graph(
        const std::vector<unsigned char> & weights,
        const std::vector<float> & activations,
        std::vector<float> & output,
        int m, int n, int k) {
    const size_t arena = 64u * 1024u * 1024u + weights.size()
            + activations.size() * sizeof(float) + output.size() * sizeof(float);
    ggml_init_params params = {arena, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_1, k, n);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    std::memcpy(ggml_get_data(w), weights.data(), weights.size());
    std::memcpy(ggml_get_data(x), activations.data(), activations.size() * sizeof(float));
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    const int threads = std::max(1, std::atoi(
            std::getenv("CK_NUM_THREADS") ? std::getenv("CK_NUM_THREADS") : "1"));
    const bool ok = ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS;
    if (ok) {
        std::memcpy(output.data(), ggml_get_data_f32(y), output.size() * sizeof(float));
    }
    ggml_free(ctx);
    return ok;
}

static bool run_case(const case_spec & spec) {
    std::vector<float> activations(static_cast<size_t>(spec.m) * spec.k);
    std::vector<float> weights_f32(static_cast<size_t>(spec.n) * spec.k);
    for (int row = 0; row < spec.m; ++row) {
        for (int col = 0; col < spec.k; ++col) {
            activations[static_cast<size_t>(row) * spec.k + col] =
                    fixture(row, col, 0.31f, 0.19f);
        }
    }
    for (int row = 0; row < spec.n; ++row) {
        for (int col = 0; col < spec.k; ++col) {
            weights_f32[static_cast<size_t>(row) * spec.k + col] =
                    fixture(row, col, 0.13f, 0.47f);
        }
    }

    const size_t q5_row = static_cast<size_t>(spec.k / QK5_1) * sizeof(block_q5_1);
    std::vector<unsigned char> weights(static_cast<size_t>(spec.n) * q5_row);
    for (int row = 0; row < spec.n; ++row) {
        quantize_row_q5_1_ref(
                weights_f32.data() + static_cast<size_t>(row) * spec.k,
                reinterpret_cast<block_q5_1 *>(
                    weights.data() + static_cast<size_t>(row) * q5_row),
                spec.k);
    }

    std::vector<float> ck(static_cast<size_t>(spec.m) * spec.n);
    std::vector<float> llama(ck.size());
    gemm_nt_q5_1_q8_1_parallel_dispatch(
            activations.data(), weights.data(), nullptr, ck.data(),
            spec.m, spec.n, spec.k);
    if (!llama_graph(weights, activations, llama, spec.m, spec.n, spec.k)) {
        return false;
    }
    size_t first = ck.size();
    float max_abs = 0.0f;
    for (size_t i = 0; i < ck.size(); ++i) {
        if (first == ck.size() && std::memcmp(&ck[i], &llama[i], sizeof(float)) != 0) {
            first = i;
        }
        if (!std::isfinite(ck[i]) || !std::isfinite(llama[i])) return false;
        max_abs = std::max(max_abs, std::fabs(ck[i] - llama[i]));
    }
    const bool pass = max_abs <= 1.0e-4f;
    std::printf("%-20s M=%d N=%d K=%d first=%zu max_abs=%.9g [%s]\n",
            spec.name, spec.m, spec.n, spec.k, first, max_abs,
            pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    ggml_cpu_init();
    const case_spec cases[] = {
        {"single_row", 1, 64, 640},
        {"m4_provider", 4, 128, 640},
        {"row_tail", 7, 96, 1024},
    };
    int failed = !activation_boundaries();
    failed += !activation_sweep();
    for (const auto & spec : cases) failed += !run_case(spec);
    std::printf("Q5_1 x Q8_1 llama.cpp production parity: %s\n",
            failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
