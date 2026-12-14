// Standalone test oracle. Run one decode per token to match CKE cache updates.
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  if (argc < 5)
    return 2;
  llama_backend_init();
  struct llama_model_params m = llama_model_default_params();
  m.n_gpu_layers = 0;
  struct llama_model *model = llama_model_load_from_file(argv[1], m);
  if (!model)
    return 3;
  struct llama_context_params p = llama_context_default_params();
  p.n_ctx = 2048;
  p.n_threads = 4;
  if (!strcmp(argv[3], "disabled"))
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  else if (strcmp(argv[3], "auto"))
    return 2;
  struct llama_context *ctx = llama_init_from_model(model, p);
  if (!ctx)
    return 4;
  int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  FILE *fp = fopen(argv[2], "wb");
  if (!fp)
    return 5;
  for (int i = 4; i < argc; i++) {
    llama_token id = atoi(argv[i]);
    if (id < 0 || id >= vocab || llama_decode(ctx, llama_batch_get_one(&id, 1)))
      return 6;
    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits || fwrite(logits, sizeof(float), vocab, fp) != (size_t)vocab)
      return 7;
  }
  int status = fclose(fp);
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return status != 0;
}
