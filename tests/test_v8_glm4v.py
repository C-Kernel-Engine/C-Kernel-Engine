import pytest
from version.v8.scripts.glm4v_v8 import decoder
from version.v8.scripts.checked_sequence_v8 import V8, compile_sequence, read
from version.v8.scripts.validate_generated_entry_v8 import validate_entry


def miniature():
    doc = read(V8 / "circuits/components/glm4v.json")
    doc.update(layers=2)
    doc["dimensions"].update(width=64, dense_width=128, heads=4, kv_heads=2,
                             head_width=16, rotary=8, vocab=128)
    return doc


def test_generated(tmp_path):
    from tests.checked_text_fixture import verify_steps

    seq = decoder(4, template=miniature())
    layout, _, _, _, run = compile_sequence(tmp_path, seq)
    validate_entry(seq.graph.circuit, tmp_path)
    verify_steps(seq, layout, run, tmp_path)


def test_shape():
    assert len(decoder(128).states) == 40
    for rotary in [0, 7, 32]:
        doc = miniature()
        doc["dimensions"]["rotary"] = rotary
        with pytest.raises(ValueError, match="rotary"):
            decoder(4, template=doc)


def test_native_prompt_and_stop_boundaries(tmp_path):
    import subprocess
    from version.v8.scripts.build_glm4v_v8 import controls

    source = tmp_path / "prompt.c"
    source.write_text(controls(miniature()["chat"]) + r"""
#include <stdlib.h>
#include <string.h>
#include <assert.h>
static int ck_rank_encode(const char *text, int *ids, int cap) {
    assert(strcmp(text, "\nHello") == 0);
    if (cap < 2) return -1;
    ids[0]=198;
    ids[1]=9703;
    return 2;
}
#include "checked_chatml.h"
int main(void) {
    const int want[] = {151331,151333,151336,198,9703,151360,151337,198,151350,151351,198};
    int ids[12] = {0};
    assert(chat_prompt("Hello",ids,10) < 0 && ids[10] == 0);
    assert(chat_prompt("Hello",ids,11) == 11 && ids[11] == 0);
    assert(!memcmp(ids,want,sizeof want));
    assert(stopped(151329) && stopped(151336) && stopped(151338) && !stopped(151337));
}
""")
    exe = tmp_path / "prompt"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I",
                    V8.parents[1] / "src/runtime", source, "-o", exe], check=True)
    subprocess.run([exe], check=True)
