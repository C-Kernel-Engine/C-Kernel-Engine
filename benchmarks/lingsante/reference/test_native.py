"""Regression tests for the candidate boundary and offline comparison."""

from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest

from check_replay import compare


def test_isolated_runner():
    root = Path(__file__).resolve().parents[3]
    runner = "benchmarks/lingsante/run.py"
    subprocess.run([sys.executable, "-I", "-S", runner, "--help"], cwd=root, check=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/audit_model_runtime_dependencies.py",
            "--candidate",
            runner,
        ],
        cwd=root,
        check=True,
    )


def test_replay_rejects_drift(tmp_path):
    scores = np.zeros(157184, dtype="<f4")
    scores[2] = 1
    for name in ("fp8-0", "continuation", "0", "1"):
        scores.tofile(tmp_path / f"{name}.f32")
    ids = list(range(8))
    reference = [dict(tokens=[1])]
    for i in range(72):
        reference.append(dict(layer=i, ids=[ids] if i >= 4 else []))
    (tmp_path / "fp8.log").write_text("\n".join(map(json.dumps, reference)))
    rows = []
    for step in range(2):
        rows.extend(
            dict(step=step, layer=i, ids=ids if i >= 4 else []) for i in range(72)
        )
        rows.append(dict(step=step, token=step + 1, next_id=2))
    log = tmp_path / "native.log"

    def run():
        log.write_text("\n".join(map(json.dumps, rows)))
        return compare(tmp_path, tmp_path, log)

    assert run()["first_step_routes_matched"] == 544
    rows[4]["ids"] = ids[::-1]
    with pytest.raises(ValueError, match="routing mismatch"):
        run()
    rows[4]["ids"] = ids
    scores[7] = 0.01
    scores.tofile(tmp_path / "1.f32")
    with pytest.raises(ValueError):
        run()


def test_streaming_reference_is_not_a_candidate():
    root = Path(__file__).resolve().parents[3]
    runner = "benchmarks/lingsante/reference/stream.py"
    subprocess.run([sys.executable, "-I", "-S", runner, "--help"], cwd=root, check=True)
    rejected = subprocess.run(
        [
            sys.executable,
            "scripts/audit_model_runtime_dependencies.py",
            "--candidate",
            runner,
        ],
        cwd=root,
        capture_output=True, text=True,
    )
    assert rejected.returncode != 0
    assert "oracle cannot be a candidate" in rejected.stderr


@pytest.mark.parametrize("shared", [False, True])
def test_bank_validation_and_private_mapping(tmp_path, shared):
    folder = Path(__file__).resolve().parent
    test = tmp_path / "probe.c"
    test.write_text(r"""
#include "session.c"
#include <assert.h>
int main(void) {
    int dir=open(".",O_RDONLY|O_DIRECTORY);
    Stage stage={.size=128,.tag={3}};
    Stats r={0};
    Bank b={0};
    assert(!bind_bank(&b,&stage,dir,"absent",&r));
    assert(!bind_bank(&b,&stage,dir,"short",&r));
    assert(!bind_bank(&b,&stage,dir,"wrong",&r));
    assert(!bind_bank(&b,&stage,dir,"swapped",&r));
    assert(!bind_bank(&b,&stage,dir,"alias",&r));
    byte *p=bind_bank(&b,&stage,dir,"good",&r);
    assert(p&&r.hits==0&&r.bytes==128);
    p[50]=7;
    assert(bind_bank(&b,&stage,dir,"good",&r)==p&&r.hits==1);
    release(b);
    Bank experts[E]={0};
    size_t resident=0;
    for(int t=0;t<128;t++){
        int ids[K];
        for(int j=0;j<K;j++) ids[j]=(t+K-1-j)%32;
        Stats step={0};
        reserve_group(experts,&resident,K,ids,t,&step);
        assert(resident==K);
        assert(step.expert_hits==(t?K-1:0));
        assert(step.evictions==(t?1:0));
        for(int j=0;j<K;j++)
            assert(bind_bank(experts+ids[j],&stage,dir,"good",&step));
        assert(step.hits==step.expert_hits);
        assert(step.bytes==128*(K-step.hits));
    }
    for(int j=0;j<E;j++) release(experts[j]);
    close(dir);
}
""")
    if shared:
        folder = Path(__file__).resolve().parents[3] / "version/v8/src"
        test.write_text(test.read_text().replace('#include "session.c"', """
enum { DEPTH=1, EXPERTS=32, TOP=5, K=TOP, E=EXPERTS };
#include "ck_mapped_bank.h"
""").replace("    int dir=open", """
    (void)invoke;
    (void)gather_row;
    int order[K], valid[K]={4,3,0,1,2}, duplicate[K]={1,2,1,3,4}, invalid[K]={0,1,2,3,E};
    assert(!order_group(valid,order));
    for(int j=0;j<K;j++) assert(valid[order[j]]==j);
    assert(order_group(duplicate,order));
    assert(order_group(invalid,order));
    int dir=open"""))
    (tmp_path / "short.bin").write_bytes(bytes(127))
    (tmp_path / "wrong.bin").write_bytes(bytes(128))
    raw = (bytes([3]) + bytes(15) + b"good").ljust(128, b"\0")
    for name in ["good", "swapped"]:
        (tmp_path / (name + ".bin")).write_bytes(raw)
    (tmp_path / "alias.bin").symlink_to("good.bin")
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Werror",
            "-I",
            folder,
            test,
            "-o",
            tmp_path / "probe",
        ],
        check=True,
    )
    subprocess.run([tmp_path / "probe"], cwd=tmp_path, check=True)
    assert (tmp_path / "good.bin").read_bytes() == raw


def test_native_multistep_replay(tmp_path):
    from check_session import compare as check

    refs = tmp_path / "ref"
    refs.mkdir()
    native = []
    layers = []
    for t in range(2):
        ids = list(range(8))
        for i in range(72):
            row = dict(step=t, layer=i, ids=ids if i >= 4 else [])
            layers.append(row)
            native.append(row)
        s = np.zeros(157184, dtype="<f4")
        s[t + 2] = 1
        s.tofile(refs / f"{t}.f32")
        s.tofile(tmp_path / f"{t}.f32")
        native.append(
            dict(
                step=t,
                token=t + 1,
                next_id=t + 2,
                seconds=1,
                expert_seconds=0.2,
                expert_hits=t * 544,
                expert_evictions=0,
                new_mapping_bytes=545 if not t else 0,
            )
        )
    mapping = dict(
        layer_bytes=[1] * 68,
        fixed_mapping_bytes=1,
        expert_limit_per_layer=8,
        expert_mapping_bytes=544,
        max_mapping_bytes=545,
    )
    native.append(
        dict(
            prompt=[1],
            tokens=[1, 2, 3],
            format="fp8",
            mlp_policy="config",
            mapping_plan=mapping,
        )
    )
    reference = tmp_path / "reference.log"
    reference.write_text("\n".join(map(json.dumps, layers)))
    path = tmp_path / "native.log"

    def replay():
        path.write_text("\n".join(map(json.dumps, native)))
        return check(path, tmp_path, reference, refs, [1], "fp8", "config")

    assert replay()["routes_matched"] == 1088
    del native[-1]["mapping_plan"]
    with pytest.raises(ValueError, match="missing mapping plan"):
        replay()
    native[-1]["mapping_plan"] = mapping
    native[-2]["expert_hits"] = 0
    with pytest.raises(ValueError, match="expert_hits"):
        replay()
    native[-2]["expert_hits"] = 544
    native[73 + 7]["ids"] = ids[::-1]
    with pytest.raises(ValueError, match="step 1, layer 7"):
        replay()
