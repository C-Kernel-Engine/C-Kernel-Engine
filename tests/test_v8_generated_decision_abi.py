"""Exercise the emitted decision ABI with a fixed two-row feature producer."""

import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from build_ir_v8 import _hydrate_manifest_template
from codegen_prefill_v8 import emit_decision_entry
from plan_decision_readout_v8 import plan_decision_readout


def test_legacy_decision_manifest_requires_readout_metadata():
    with pytest.raises(RuntimeError, match="reconvert the checkpoint"):
        _hydrate_manifest_template({"config": {
            "model": "qwen35", "decision_attention": "block_bidirectional",
            "decode_kv_cache_dtype": "bf16",
        }})


def test_public_decision_uses_selected_provider_before_publishing(tmp_path):
    kernel_id = "decision_slot_lm_bf16_f32"
    provider = json.loads((ROOT / f"version/v8/kernel_maps/{kernel_id}.json").read_text())
    config = dict(decision_slot_capacity=2, embed_dim=2, vocab_size=4, logits_layout="last",
                  decision_entry_contract={"kernel_id": kernel_id, "function": provider["impl"]["function"]})
    lm = {"idx": 0, "op": "logits", "args": [
        {"name": "A", "buffer_ref": "hidden", "source": "activation:hidden", "expr": "hidden_rows"},
        {"name": "B", "weight_ref": "head", "source": "weight:head", "expr": "packed_head"}]}
    ir = {"config": config, "operations": [lm], "memory": {
        "activations": {"buffers": [{"name": "hidden", "dtype": "fp32"}]},
        "weights": {"entries": [{"name": "head", "dtype": "bf16", "size": 16}]}}}
    plan_decision_readout(ir, {kernel_id: provider})
    selected = ir["operations"][-1]
    assert selected["call_abi"]["kernel_id"] == kernel_id
    # Instrument the real provider boundary. Bypassing it in generated C must fail
    # even if inline arithmetic happens to return the same numbers.
    setup = r"""
#include "ckernel_decision_tensor_ops.h"
#include <string.h>
#define CK_EXPORT
#define CK_PROFILE_VARS()
#define CK_PROFILE_BEGIN()
#define CK_PROFILE_END(...)
enum { EMBED_DIM = 2, MAX_SEQ_LEN = 2, VOCAB_SIZE = 4 };
typedef struct { int pos; } CKModel;
static CKModel state;
static CKModel *g_model = &state;
static const float hidden_rows[] = {19, 23, 2, -1};
static const uint16_t packed_head[] = {0,0, 0x3f80,0x4000, 0,0, 0x4000,0x3f80};
int provider_calls;
int position(void) { return state.pos; }
static void ck_prefill_range(CKModel *model, const int32_t *tokens, int n, int pos, int publish) {
    model->pos = pos + n;
}
static void ck_parallel_prefill_release_transient_caches(void) {}
static int ck_model_cancel_requested(void) { return 0; }
static int observe(const float *x, const uint16_t *head, int width, int vocab,
                   const int32_t *slots, int count, int capacity, float *raw, float *probs) {
    ++provider_calls;
    return ck_decision_slot_lm_bf16_f32(x, head, width, vocab, slots, count, capacity, raw, probs);
}
#define ck_decision_slot_lm_bf16_f32 observe
"""
    source = tmp_path / "entry.c"
    source.write_text(setup + emit_decision_entry(selected, config, 2))
    lib = tmp_path / "entry.so"
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-I", str(ROOT / "include"),
                    str(source), *(str(ROOT / s) for s in provider["impl"]["sources"]),
                    "-lm", "-o", str(lib)], check=True)
    native = ct.CDLL(str(lib))
    block = native.ck_model_decision_block
    block.argtypes = [ct.POINTER(ct.c_int32), ct.c_int, ct.POINTER(ct.c_int32), ct.c_int,
                      *(3 * [ct.POINTER(ct.c_float)])]
    tokens = (ct.c_int32 * 2)(2, 1)
    slots = (ct.c_int32 * 3)(3, 1, 0)
    logits, probs, features = [(ct.c_float * 3)(-99, -99, -99) for _ in range(3)]
    calls = ct.c_int.in_dll(native, "provider_calls")
    assert native.ck_model_decision_slot_capacity() == 2
    assert block(tokens, 2, slots, 3, logits, probs, features) == -1
    assert native.position() == calls.value == 0
    for output in (logits, probs, features):
        assert output[:] == [-99] * 3
    assert block(tokens, 2, slots, 2, logits, probs, features) == 0
    assert native.position() == 2 and calls.value == 1
    assert features[:] == [2, -1, -99]
    assert logits[:] == [3, 0, -99]
    expected = np.exp([0., -3.])
    np.testing.assert_allclose(probs[:2], expected / expected.sum(), rtol=1e-6)
    assert probs[2] == -99
