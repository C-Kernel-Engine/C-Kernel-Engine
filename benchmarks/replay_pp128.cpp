// One CPU request per process. The driver rotates the order of the three builds.
// Inputs are trusted local v8 generated libraries or GGUFs for the pinned llama.cpp.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int prompt = 128, steps = 8, capacity = 512, workers = 12;

template<class T> T symbol(void *lib, const char *name) {
    auto fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) throw std::runtime_error(name);
    return fn;
}

template<class Run, class Read>
void measure(int vocab, Run run, Read read, const char *path) {
    if (vocab <= 108) throw std::runtime_error("invalid vocabulary");
    std::vector<int32_t> ids(prompt + steps, 100);
    for (int i = 0; i < steps; ++i) ids[prompt + i] = 101 + i;
    std::vector<float> rows(size_t(vocab) * (steps + 1));
    double pp = 0, tg = 0;
    for (int i = 0; i <= steps; ++i) {
        auto start = Clock::now();
        run(ids.data() + (i ? prompt + i - 1 : 0), i ? 1 : prompt);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        (i ? tg : pp) += ms;
        auto logits = read(prompt + i);
        if (!logits || !std::all_of(logits, logits + vocab, [](float x){ return std::isfinite(x); }))
            throw std::runtime_error("missing or invalid logits");
        std::copy_n(logits, vocab, rows.data() + size_t(i) * vocab);
    }
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(float));
    file.close();
    if (!file) throw std::runtime_error("cannot save logits");
    std::cout << "PP128 " << pp << " " << tg << " " << vocab << std::endl;
}

int main(int argc, char **argv) try {
    if (argc != 4) throw std::runtime_error("usage: replay_pp128 cke|llama bundle-or-gguf output.f32");
    std::string path = argv[2];
    if (std::string(argv[1]) == "cke") {
        void *lib = dlopen((path + "/libmodel.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) throw std::runtime_error(dlerror());
        auto init = symbol<int(*)(const char *, const char *)>(lib, "ck_model_init_with_manifest");
        auto embed = symbol<int(*)(const int32_t *, int)>(lib, "ck_model_embed_tokens");
        auto forward = symbol<int(*)(float *)>(lib, "ck_model_forward");
        auto decode = symbol<int(*)(int32_t, float *)>(lib, "ck_model_decode");
        auto logits = symbol<float*(*)()>(lib, "ck_model_get_logits");
        auto position = symbol<int(*)()>(lib, "ck_model_get_active_tokens");
        if (init((path + "/weights.bump").c_str(), (path + "/weights_manifest.map").c_str()))
            throw std::runtime_error("model init");
        int vocab = symbol<int(*)()>(lib, "ck_model_get_vocab_size")();
        int stride = symbol<int(*)()>(lib, "ck_model_get_logits_stride")();
        if (symbol<int(*)()>(lib, "ck_model_get_context_window")() != capacity || stride != 0)
            throw std::runtime_error("expected context 512 with last logits");
        measure(vocab, [&](int32_t *ids, int n) {
            if (n == 1 ? decode(*ids, nullptr) : (embed(ids, n) || forward(nullptr)))
                throw std::runtime_error("CKE forward");
        }, [&](int at) {
            if (position() != at) throw std::runtime_error("CKE position");
            return logits();
        }, argv[3]);
        symbol<void(*)()>(lib, "ck_model_free")();
    } else if (std::string(argv[1]) == "llama") {
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        auto model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) throw std::runtime_error("GGUF load");
        auto cp = llama_context_default_params();
        cp.n_ctx = capacity;
        cp.n_batch = cp.n_ubatch = prompt;
        cp.n_threads = cp.n_threads_batch = workers;
        auto ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("context");
        auto batch = llama_batch_ext_init(ctx);
        if (!batch) throw std::runtime_error("batch");
        llama_pos pos = 0;
        measure(llama_vocab_n_tokens(llama_model_get_vocab(model)), [&](int32_t *ids, int n) {
            llama_batch_ext_clear(batch);
            for (int i = 0; i < n; ++i, ++pos) {
                if (llama_batch_ext_add_token(batch, 0, ids[i]) != i ||
                    !llama_batch_ext_set_pos(batch, i, &pos) ||
                    !llama_batch_ext_set_output_logits(batch, i, i == n - 1))
                    throw std::runtime_error("batch input");
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
                throw std::runtime_error("llama_process");
            llama_synchronize(ctx);
        }, [&](int at) {
            if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) != at - 1)
                throw std::runtime_error("llama position");
            return llama_get_logits_ith(ctx, -1);
        }, argv[3]);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    } else throw std::runtime_error("unknown engine");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
