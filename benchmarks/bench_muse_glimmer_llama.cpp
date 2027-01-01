// Reference for bench_muse_glimmer_gguf.py. Use -DCK_BENCH_IK for ik_llama.cpp.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(CK_MUSE_IK) && !defined(CK_BENCH_IK)
#define CK_BENCH_IK
#endif

#if defined(CK_MUSE_IK) && !defined(CK_BENCH_IK)
#define CK_BENCH_IK 1
#endif

// IK requires an explicit starting position for each batch.
static int evaluate(llama_context *ctx, llama_token *ids, int count, int pos) {
#ifdef CK_BENCH_IK
    return llama_decode(ctx, llama_batch_get_one(ids, count, pos, 0));
#else
    (void)pos;
    return llama_decode(ctx, llama_batch_get_one(ids, count));
#endif
}

using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) {
    const bool fixed = argc == 5 && std::strcmp(argv[4], "--fixed-history") == 0;
    if ((argc != 3 && argc != 4 && !fixed) || std::atoi(argv[2]) <= 0) {
        std::fprintf(stderr, "usage: %s MODEL.gguf THREADS [prompt.ids [--fixed-history]]\n", argv[0]);
        return 1;
    }
    const bool rollover = argc >= 4;
    std::vector<llama_token> storage;
    if (rollover) {
        std::ifstream file(argv[3]);
        if (!file) return 1;
        while (file >> std::ws && !file.eof()) {
            int id;
            if (!(file >> id) || id < 0 || id >= 202048 || storage.size() >= 11008) return 1;
            storage.push_back(id);
        }
        if (file.bad()) return 1;
    } else {
        storage.push_back(200000);
        for (int i = 1; i < 32; ++i) storage.push_back(i + 950);
    }
    const int tokens = int(storage.size()) - (fixed ? 8 : 0);
    if (tokens <= 0 || tokens > 11000) return 1;
    auto *prompt = storage.data();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(512, (tokens + 8 + 255) / 256 * 256);
    if (rollover) cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = std::atoi(argv[2]);
#ifdef CK_BENCH_IK
    // IQK flash attention aborts on FP32 KV and non-flash rejects FP32 V.
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn = true;
#else
    cp.type_k = cp.type_v = GGML_TYPE_F32;
#endif
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
    auto n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const char *trials = std::getenv("CK_MUSE_TRIALS");
    const int repeats = trials ? std::atoi(trials) : (rollover ? 1 : 5);
    if (repeats < 1 || n <= 0) return 1;
    const char *path = std::getenv("CK_MUSE_LOGITS");
    auto *dump = path ? std::fopen(path, "wb") : nullptr;
    if (path && !dump) return 1;
    for (int rep = 0; rep <= repeats; ++rep) {
#ifdef CK_BENCH_IK
        llama_kv_cache_clear(ctx);
#else
        llama_memory_clear(llama_get_memory(ctx), true);
#endif
        auto start = Clock::now(), mid = start;
        int offset = 0;
        for (; offset + 256 < tokens; offset += 256) {
            if (evaluate(ctx, prompt+offset, 256, offset)) return 3;
        }
        llama_token id = 0;
        for (int i = 0; i <= 8; i++) {
            if (fixed && i) id = prompt[tokens + i - 1];
            if (evaluate(ctx, i ? &id : prompt+offset, i ? 1 : tokens-offset,
                         i ? tokens+i-1 : offset)) return 3;
            auto x = llama_get_logits_ith(ctx, -1);
            if (!x) return 4;
            if (!rep && dump && std::fwrite(x, sizeof(float), n, dump) != size_t(n)) return 5;
            id = std::max_element(x, x + n) - x;
            if (!i) mid = Clock::now();
            std::printf("%d ", id);
        }
        auto end = Clock::now();
        std::printf("pp %.8f tg %.8f\n", tokens / std::chrono::duration<double>(mid-start).count(),
                    8 / std::chrono::duration<double>(end-mid).count());
        std::fflush(stdout);
    }
    llama_free(ctx);
    if (dump && std::fclose(dump)) return 5;
#ifdef CK_BENCH_IK
    llama_free_model(model);
#else
    llama_model_free(model);
#endif
    llama_backend_free();
}
