"""Exercise the reset-only generated-model ABI, including mismatched token tables."""
import json
from pathlib import Path
import subprocess


ABI = r"""
#include "ck_model_abi_v8.h"
#include <math.h>
static int position, sum;
static float scores[8];
static int32_t offsets[8] = {0,1,2,3,4,5,6,7};
int ck_model_init(const char *path) { return !path; }
int ck_model_embed_tokens(const int32_t *tokens, int count) { return 0; }
int ck_model_forward(float *out) { return 0; }
#if MODE != 5
uint32_t ck_model_get_abi_version(void) { return CK_MODEL_ABI_V8_VERSION; }
#if MODE != 4
uint64_t ck_model_get_capabilities(void) {
    return CK_MODEL_CAP_INIT | CK_MODEL_CAP_AUTOREGRESSIVE_DECODE;
}
int ck_model_get_runtime_descriptor(CKModelRuntimeDescriptorV8 *out, size_t size) {
    if (!out || size < sizeof(*out)) return -1;
    *out = (CKModelRuntimeDescriptorV8){
        .struct_size = sizeof(*out), .abi_version = CK_MODEL_ABI_V8_VERSION,
        .capabilities = ck_model_get_capabilities(), .artifact_role = CK_MODEL_ROLE_DECODER,
        .context_length = 16, .vocab_size = 8,
    };
    return 0;
}
#endif
#endif
void ck_model_free(void) {}
int ck_model_get_active_tokens(void) { return position; }
int ck_model_get_context_window(void) { return 16; }
int ck_model_get_vocab_size(void) { return 8; }
int ck_model_get_vocab_strings_size(void) { return 8; }
const int32_t *ck_model_get_vocab_offsets(void) { return offsets; }
const uint8_t *ck_model_get_vocab_strings(void) {
    return (const uint8_t *)(MODE == 2 ? "bacdefgh" : "abcdefgh");
}
void ck_model_kv_cache_reset(void) { position = sum = 0; }
float *ck_model_get_logits(void) { return scores; }
int ck_model_decode(int32_t token, float *ignored) {
    sum = (sum+token+1)%8;
    for (int i = 0; i < 8; ++i) scores[i] = 0;
    scores[(sum + (MODE == 1 && position%3 == 0))%8] = MODE == 3 ? NAN : 1;
    ++position;
    return 0;
}
"""


def test_external_abi(tmp_path):
    root = Path(__file__).resolve().parents[1]
    host = tmp_path/"external"
    loader = tmp_path/"loader.o"
    subprocess.run(["cc", "-std=c11", "-O2", "-Iinclude", "-DCK_CLI_V8_NO_MAIN",
                    "-ffunction-sections", "-fdata-sections", "-c", "version/v8/src/ck_cli_v8.c",
                    "-o", loader], cwd=root, check=True)
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Iinclude",
                    "src/runtime/checked_mtp_external.c", "src/runtime/checked_mtp_decode.c",
                    loader, "-Wl,--gc-sections", "-ldl", "-lm", "-o", host], cwd=root, check=True)
    for mode, name in enumerate(("target", "assistant", "bad_ids", "nan", "partial_abi", "absent_abi")):
        folder = tmp_path/name
        folder.mkdir()
        subprocess.run(["cc", "-I", root / "include", "-shared", "-fPIC", "-x", "c", "-", f"-DMODE={mode}",
                        "-o", folder/"libmodel.so"], input=ABI, text=True, check=True)

    def run(name, depth, success=True):
        result = subprocess.run([host, "target", name, str(depth), "12", "1", "2", "1", "2"],
                                cwd=tmp_path, text=True, capture_output=True, env={})
        if success:
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)
        assert result.returncode != 0 and not result.stdout
        if name in ("partial_abi", "absent_abi"):
            assert "missing or incomplete v8 capability ABI" in result.stderr

    baseline = run("lookup", 0)
    for depth in (1, 2, 4):
        actual = run("assistant", depth)
        assert actual["tokens"] == baseline["tokens"]
        assert actual["corrections"] > 0
        assert run("lookup", depth)["tokens"] == baseline["tokens"]
    for bad in ("target", "bad_ids", "nan", "partial_abi", "absent_abi", "missing"):
        run(bad, 3, False)
