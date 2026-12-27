// Reference for bench_muse_glimmer_gguf.py. Build against the pinned llama.cpp.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) {
    if ((argc != 3 && argc != 4) || std::atoi(argv[2]) <= 0) {
        std::fprintf(stderr, "usage: %s MODEL.gguf THREADS [rollover.ids]\n", argv[0]);
        return 1;
    }
    const bool rollover = argc == 4;
    const int tokens = rollover ? 2304 : 32;
    llama_token prompt[2304] = {200000};
    if (rollover) {
        auto *file = std::fopen(argv[3], "r");
        if (!file) return 1;
        for (int j = 0; j < tokens; ++j) {
            if (std::fscanf(file, "%d", prompt+j) != 1 || prompt[j] < 0 || prompt[j] >= 202048) {
                std::fclose(file);
                return 1;
            }
        }
        char extra;
        const int trailing = std::fscanf(file, " %c", &extra);
        std::fclose(file);
        if (trailing != EOF) return 1;
    } else {
        for (int i = 1; i < tokens; ++i) prompt[i] = i + 950;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = rollover ? 2560 : 512;
    if (rollover) cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = std::atoi(argv[2]);
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
    auto n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int rep = 0; rep < (rollover ? 2 : 6); ++rep) {
        llama_memory_clear(llama_get_memory(ctx), true);
        auto start = Clock::now(), mid = start;
        int offset = 0;
        for (; offset + 256 < tokens; offset += 256) {
            if (llama_decode(ctx, llama_batch_get_one(prompt+offset, 256))) return 3;
        }
        llama_token id = 0;
        for (int i = 0; i <= 8; i++) {
            if (llama_decode(ctx, llama_batch_get_one(i ? &id : prompt+offset, i ? 1 : tokens-offset))) return 3;
            auto x = llama_get_logits_ith(ctx, -1);
            if (!x) return 4;
            id = std::max_element(x, x + n) - x;
            if (!i) mid = Clock::now();
            std::printf("%d ", id);
        }
        auto end = Clock::now();
        std::printf("pp %.3f tg %.3f\n", tokens / std::chrono::duration<double>(mid-start).count(),
                    8 / std::chrono::duration<double>(end-mid).count());
        std::fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
