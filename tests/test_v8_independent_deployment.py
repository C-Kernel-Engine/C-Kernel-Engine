"""The release gate runs a real generated graph without a host filesystem."""
import json
from pathlib import Path
import subprocess

import pytest

from tests.test_v8_checked_multi_entry import circuit
from version.v8.scripts.certify_independent_deployment_v8 import (
    STATIC_LINK_FLAGS, certify, check_static, digest,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph


@pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP")
def test_isolated_checked_graph(tmp_path):
    graph = circuit()
    config = dict(model=graph["name"], arch=graph["name"], num_layers=1, embed_dim=4,
                  num_heads=1, num_kv_heads=1, head_dim=4, intermediate_size=4,
                  context_length=1, max_seq_len=1, vocab_size=4,
                  activation_buffer_dtypes={k: "i32" for k in graph["activation_buffers"] if k != "scores"})
    source = dict(config=config, entries=[], quant_summary={}, template=graph)
    layout, _, _, _, _ = compile_native_graph(tmp_path, source, graph, emit_object=True)
    obj = tmp_path/"generated.o"
    identity = json.loads((tmp_path/"build-identity.json").read_text())
    assert digest(obj) == identity["object_sha256"]
    memory = layout["memory"]
    offsets = {a["name"]: a["abs_offset"] for a in memory["activations"]["buffers"]}
    main = tmp_path/"main.c"
    main.write_text(f"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
extern int ck_synthetic_prefill(uint8_t *,size_t);
extern const char *ck_checked_bundle_build_identity(void);
int main(void) {{
    _Alignas(64) static uint8_t arena[{memory['arena']['total_size']}];
    if (strcmp(ck_checked_bundle_build_identity(),"{identity['build_identity_sha256']}")) return 1;
    if (getenv("PATH") || access("/etc/passwd",F_OK)==0 || access("generated.so",F_OK)==0) return 2;
    FILE *f = fopen("bias","r");
    float score[4] = {{0,0,-1,99}};
    if (!f || fscanf(f,"%f",score+1)!=1 || scanf("%f",score)!=1) return 3;
    memcpy(arena+{offsets['scores']},score,sizeof(score));
    if (ck_synthetic_prefill(arena,sizeof(arena))) return 4;
    int32_t id;
    memcpy(&id,arena+{offsets['selected']},sizeof(id));
    printf("%d\\n",id);
    return 0;
}}
""")
    binary = tmp_path/"run"
    subprocess.run(["cc", *STATIC_LINK_FLAGS, main, obj, "-lm", "-o", binary], check=True)
    asset = tmp_path/"bias"
    asset.write_text("0.5")
    report = certify(binary, [asset], b"0.1\n", b"1\n")
    assert len(report["isolated_seconds"]) == 2
    assert report["files_sha256"] == {"run": digest(binary), "bias": digest(asset)}
    with pytest.raises(RuntimeError, match="isolated run"):
        certify(binary, [], b"0.1\n", b"1\n")
    with pytest.raises(ValueError, match="output mismatch"):
        certify(binary, [asset], b"0.9\n", b"1\n")
    with pytest.raises(ValueError, match="only data"):
        certify(binary, [tmp_path/"generated.so"], b"0.1\n", b"1\n")


def test_reject_dynamic_and_plugin(tmp_path):
    code = tmp_path/"plugin.c"
    code.write_text('#include <dlfcn.h>\nint main(void) { return dlopen("plugin.so", RTLD_NOW) != 0; }')
    exe = tmp_path/"run"
    subprocess.run(["cc", code, "-ldl", "-o", exe], check=True)
    with pytest.raises(ValueError, match="static ELF"):
        check_static(exe)
    bad = subprocess.run(["cc", *STATIC_LINK_FLAGS, code, "-ldl", "-o", exe], capture_output=True)
    assert bad.returncode != 0 and b"__wrap_dlopen" in bad.stderr


def test_discovery_enumerates_targets_without_claiming_inference(tmp_path):
    root = Path(__file__).resolve().parents[1]
    launcher = root/"version/v8/scripts/cks-v8-run"
    assert b"discover deployment" in subprocess.check_output([launcher, "discover"])
    cmd = [launcher, "discover", "deployment", "--json"]
    report = json.loads(subprocess.check_output(cmd))
    assert {row["source"] for row in report.values()} == {
        "guide", "family", "architecture", "regression", "circuit", "mtp", "vision"}
    assert all(row["status"] == "unverified" for row in report.values())
    names = {r["name"] for r in report.values()}
    assert {"Nemotron 3.5 Decision", "Baidu Unlimited-OCR", "Mochi 1 preview"} <= names
    assert {p.stem for p in (root/"version/v8/circuits").glob("*.json")} <= names
    for p in (root/"version/v8/regression").glob("families*.json"):
        assert {row["id"] for row in json.loads(p.read_text())["families"]} <= names
    target = "family-nemotron-3-5-decision"
    missing = subprocess.run([*cmd, "--model", target, "--verify", tmp_path, tmp_path],
                             capture_output=True)
    assert missing.returncode and json.loads(missing.stdout)[target]["status"] == "fail"
    assert subprocess.run([*cmd, "--model", "unknown"], capture_output=True).returncode != 0
