// Test oracle for llama.cpp f3e182816. Emit post-norm states aligned with
// the following prompt token. The final state has no teacher token.
#include "llama.h"
#include "llama-ext.h"

#include <cstdio>
#include <cstring>

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: capture MODEL.gguf PROMPT NEW_OUTPUT.f32\n");
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    llama_set_embeddings_nextn(ctx, true, false);
    llama_token ids[512];
    int n = llama_tokenize(llama_model_get_vocab(model), argv[2], strlen(argv[2]), ids, 512, true, false);
    if (n < 2 || n > 512 || llama_decode(ctx, llama_batch_get_one(ids, n))) return 4;
    auto data = llama_get_embeddings_nextn(ctx);
    if (!data) return 5;
    auto f = fopen(argv[3], "wbx");
    if (!f) return 6;
    const size_t width = llama_model_n_embd(model);
    const size_t count = width * (n - 1);
    size_t written = fwrite(data, sizeof(float), count, f);
    if (fclose(f) || written != count) return 7;
    for (int i = 1; i < n; i++) printf("%d ", ids[i]);
    printf("\n");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
