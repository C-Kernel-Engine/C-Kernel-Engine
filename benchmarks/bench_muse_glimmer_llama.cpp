// Reference for bench_muse_glimmer_gguf.py. Build against the pinned llama.cpp.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) {
    if (argc != 3 || std::atoi(argv[2]) <= 0) {
        std::fprintf(stderr, "usage: %s MODEL.gguf THREADS\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = std::atoi(argv[2]);
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
    auto n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int rep = 0; rep < 6; ++rep) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_token prompt[32] = {200000};
        for (int i = 1; i < 32; i++) prompt[i] = i + 950;
        auto start = Clock::now(), mid = start;
        llama_token id = 0;
        for (int i = 0; i <= 8; i++) {
            if (llama_decode(ctx, llama_batch_get_one(i ? &id : prompt, i ? 1 : 32))) return 3;
            auto x = llama_get_logits_ith(ctx, -1);
            if (!x) return 4;
            id = std::max_element(x, x + n) - x;
            if (!i) mid = Clock::now();
            std::printf("%d ", id);
        }
        auto end = Clock::now();
        std::printf("pp %.3f tg %.3f\n", 32 / std::chrono::duration<double>(mid-start).count(),
                    8 / std::chrono::duration<double>(end-mid).count());
        std::fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
