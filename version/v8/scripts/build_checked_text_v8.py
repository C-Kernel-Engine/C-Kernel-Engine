"""Build a checked single-entry native text bundle from verified weights."""

import json
import subprocess
from version.v8.scripts.checkpoint_preflight_v8 import headers, preflight
from version.v8.scripts.build_nano_v8 import emit, index, pack
from version.v8.scripts.checked_sequence_v8 import V8, compile_sequence, read
from version.v8.scripts.validate_generated_entry_v8 import validate_entry, memory_html


def byte_alphabet():
    visible = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174]
    inverse = {chr(b): b for b in visible}
    for i, b in enumerate(b for b in range(256) if b not in visible):
        inverse[chr(256 + i)] = b
    return inverse


def build_entry(weights, dest, seq, view, tokenizer, embedding, mode, sources, controls=""):
    from version.v8.scripts.bringup_checklist_v8 import declaration, CHECKED

    doc, _ = seq.finish()
    component = CHECKED[doc["name"]][0]
    checks = declaration(
        doc,
        read(V8 / "kernel_maps/KERNEL_REGISTRY.json")["kernels"],
        V8 / f"circuits/components/{component}.json",
    )
    for check in checks.values():
        if check["status"] != "pass":
            raise ValueError(check)
    preflight(seq, view(seq, headers(weights, seq.template)))
    folder = dest / "base"
    layout, *_ = compile_sequence(folder, seq)
    report = validate_entry(seq.graph.circuit, folder)
    (folder / "verification.json").write_text(json.dumps(report, indent=2))
    (folder / "verification.html").write_text(memory_html(report))
    tensors = view(seq, index(weights, seq.template))
    tokenizer(weights, dest)
    memory = layout["memory"]
    pack(folder, seq, memory, tensors)
    header = (
        f"#define VOCAB {seq.d['vocab']}\n" + controls + emit(folder, seq, memory, embedding_name=embedding)
    )
    (dest / "entries.h").write_text(header)
    link(dest, mode, sources)


def link(dest, mode, sources):
    root = V8.parents[1]
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wl,--gc-sections",
            "-D" + mode,
            "-D_GNU_SOURCE",
            "-I",
            dest,
            "-I",
            root / "include",
            *[root / "src/tokenizer" / source for source in sources],
            root / "src/runtime/checked_text_session.c",
            root / "src/kernels/topk_kernels.c",
            dest / "base/generated.o",
            "-lm",
            "-o",
            dest / "ck-chat",
        ],
        check=True,
    )
