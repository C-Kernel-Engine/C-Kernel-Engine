"""Check the generated explicit positions entry and its provider bindings."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "version/v8/scripts"
sys.path.insert(0, str(SCRIPTS))
from codegen_prefill_v8 import _emit_positioned_prefill_feature_api, _positioned_prefill_feature_output
from positioned_feature_prefill_v8 import bind_positioned_rotary


PROVIDER = "mrope_qk_text_imrope_positions_bf16_pytorch_storage"
CAPABILITY = "text_imrope_positions_bf16_input_pytorch_bf16_compute_bf16_output"


def fixture():
    kernel = json.loads((SCRIPTS.parent / "kernel_maps" / (PROVIDER + ".json")).read_text())
    kernel["_source_file"] = PROVIDER + ".json"
    args = [
        {"name": param["name"], "source": param["source"], "expr": param["name"]}
        for param in kernel["call_abi"]["params"] if param["name"] != "positions"
    ]
    args.append({"name": "pos_offset", "source": "runtime:pos", "expr": "model->rope_pos"})
    ops = [
        {"op": "rope_qk", "section": "body", "layer": 0, "args": args},
        {"op": "final_rmsnorm", "section": "footer", "args": [
            {"name": "output", "source": "output:output", "buffer_ref": "embedded_input",
             "expr": "(float*)(model->bump + A_EMBEDDED_INPUT)"},
            {"name": "d_model", "expr": "8"}, {"name": "aligned_embed_dim", "expr": "8"},
        ]},
    ]
    contract = {"kernel_id": PROVIDER, "contract_id": CAPABILITY}
    return ops, contract, {"kernels": [kernel]}


def test_bind_positioned_provider_and_all_row_output():
    ops, contract, registry = fixture()
    bind_positioned_rotary({"operations": ops}, contract, registry)
    alternative = ops[0]["positioned_feature_prefill"]
    assert alternative["call_abi"]["kernel_id"] == PROVIDER
    assert alternative["resolved_contract"]["contract_id"] == CAPABILITY
    assert alternative["args"][2]["expr"] == "g_positioned_prefill_positions"
    assert "pos_offset" not in {a["name"] for a in alternative["args"]}
    config = {"embed_dim": 8, "positioned_feature_prefill": contract}
    assert _positioned_prefill_feature_output(ops, config)[0] == 1
    ops[1]["prefill_row_selection"] = {"selection": "last"}
    with pytest.raises(ValueError, match="all normalized rows"):
        _positioned_prefill_feature_output(ops, config)


@pytest.mark.parametrize("bad", ["missing", "capability", "axis", "other_rope", "binding"])
def test_reject_unresolved_or_incompatible_position_inputs(bad):
    ops, contract, registry = fixture()
    if bad == "missing":
        registry["kernels"].clear()
    elif bad == "capability":
        registry["kernels"][0]["numerical_capabilities"][0]["status"] = "experimental"
    elif bad == "axis":
        registry["kernels"][0]["inputs"][2]["layout"] = "token_major"
    elif bad == "other_rope":
        ops[0]["op"] = "rope_q"
    else:
        ops[0]["args"][2]["source"] = "dim:wrong"
    with pytest.raises(ValueError):
        bind_positioned_rotary({"operations": deepcopy(ops)}, contract, registry)


def test_native_entry_rejection_and_recovery(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("C compiler unavailable")
    c = tmp_path / "fixture.c"
    exe = tmp_path / "fixture"
    c.write_text("""
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#define CK_EXPORT
#define MAX_SEQ_LEN 8
#define EMBED_DIM 8
static int ready = 1;
static int *g_model = &ready;
static const int32_t *g_positioned_prefill_positions;
static float *g_positioned_prefill_features;
static int g_positioned_prefill_completed;
static int reject;
static void ck_model_kv_cache_reset(void) {}
static void ck_prefill_from_embedded(int *model, int tokens) {
    (void)model;
    if (reject) return;
    for (int i = 0; i < tokens * EMBED_DIM; ++i) {
        g_positioned_prefill_features[i] = g_positioned_prefill_positions[i % (4 * tokens)] + i;
    }
    g_positioned_prefill_completed = 1;
}
""" + _emit_positioned_prefill_feature_api() + """
int main(void) {
    int32_t positions[8] = {0,1,2,3,4,5,6,7};
    float features[16] = {0};
    assert(ck_model_prefill_positioned_features(2, positions, 7, features, 16) < 0);
    assert(ck_model_prefill_positioned_features(2, positions, 8, features, 15) < 0);
    positions[0] = -1;
    assert(ck_model_prefill_positioned_features(2, positions, 8, features, 16) < 0);
    positions[0] = 1;
    reject = 1;
    assert(ck_model_prefill_positioned_features(2, positions, 8, features, 16) < 0);
    assert(features[0] == 0 && features[15] == 0);
    reject = 0;
    assert(ck_model_prefill_positioned_features(2, positions, 8, features, 16) == 0);
    assert(features[0] == 1 && features[15] == 22);
    assert(!g_positioned_prefill_features && !g_positioned_prefill_positions);
    return 0;
}
""")
    subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", str(c), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
