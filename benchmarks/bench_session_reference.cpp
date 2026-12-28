// Resident CPU GGUF reference for plan_generated_session's forced token stream.
// Build separately against llama.cpp and ik_llama.cpp (-DCK_BENCH_IK).
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) return 1;
    char *end = nullptr;
    const long workers = argc == 5 ? std::strtol(argv[4], &end, 10) : 1;
    if ((end && *end) || workers < 1 || workers > 1024) return 1;
    const int prompt = std::atoi(argv[2]), context = std::atoi(argv[3]);
    if (prompt <= 0 || prompt > 512 || context < prompt+4) return 1;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    auto c = llama_context_default_params();
    c.n_ctx = context;
    c.n_batch = c.n_ubatch = 512;
    c.n_threads = c.n_threads_batch = static_cast<int>(workers);
#ifdef CK_BENCH_IK
    c.flash_attn = true;
#else
    c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
#endif
    auto *ctx = llama_init_from_model(model, c);
    if (!ctx) return 3;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab <= 205 || fwrite(&vocab, sizeof(vocab), 1, stdout) != 1 || fflush(stdout)) return 4;
    std::vector<llama_token> ids(prompt);
    std::vector<float> out(5 * size_t(vocab));
    int pos = 0;
    int command;
    while ((command = getchar()) != EOF) {
        // Continuous session: accept one append length and preserve KV and recurrent state.
        if (command == 'a') {
            int n;
            if (fread(&n, sizeof(n), 1, stdin) != 1 || pos < 0 || n < 1 || n > prompt || pos > context-n)
                return 8;
            for (int i = 0; i < n; ++i) ids[i] = 100 + (pos+i) % 97;
#ifdef CK_BENCH_IK
            auto b = llama_batch_get_one(ids.data(), n, pos, 0);
#else
            auto b = llama_batch_get_one(ids.data(), n);
#endif
            auto start = std::chrono::steady_clock::now();
            if (llama_decode(ctx, b)) return 5;
            const float *v = llama_get_logits_ith(ctx, -1);
            if (!v) return 6;
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if (fwrite(&seconds, sizeof(seconds), 1, stdout) != 1 ||
                fwrite(v, sizeof(float), vocab, stdout) != size_t(vocab) || fflush(stdout))
                return 7;
            pos += n;
            continue;
        }
        if (command != 'r' || pos > 0) return 8;
        pos = -1; // Repeated resets are allowed. Appending after a reset trial is not.

#ifdef CK_BENCH_IK
        llama_kv_cache_clear(ctx);
#else
        llama_memory_clear(llama_get_memory(ctx), true);
#endif
        for (int i = 0; i < prompt; ++i) ids[i] = 100 + i % 97;
        double times[5];
        for (int i = 0; i < 5; ++i) {
            if (i) ids[0] = 201 + i;
#ifdef CK_BENCH_IK
            auto b = llama_batch_get_one(ids.data(), i ? 1 : prompt, i ? prompt+i-1 : 0, 0);
#else
            auto b = llama_batch_get_one(ids.data(), i ? 1 : prompt);
#endif
            auto start = std::chrono::steady_clock::now();
            if (llama_decode(ctx, b)) return 5;
            const float *v = llama_get_logits_ith(ctx, -1);
            if (!v) return 6;
            times[i] = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            memcpy(out.data()+i*vocab, v, vocab*sizeof(float));
        }
        if (fwrite(times, sizeof(double), 5, stdout) != 5 ||
            fwrite(out.data(), sizeof(float), out.size(), stdout) != out.size() || fflush(stdout))
            return 7;
    }
    llama_free(ctx);
#ifdef CK_BENCH_IK
    llama_free_model(model);
#else
    llama_model_free(model);
#endif
    llama_backend_free();
}
