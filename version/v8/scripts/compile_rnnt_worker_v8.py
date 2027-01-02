"""Package a checked chunked Conformer + RNNT composition for the transducer ABI."""
import argparse
import json
import shutil
import platform
import subprocess
from pathlib import Path

from version.v8.scripts.run_nemotron_asr_waveform import (
    Acoustic, build_acoustic, WIDTH, LAYERS, LEFT_CONTEXT, TAPS, attention_ranges, digest,
)
from version.v8.scripts.build_nemotron_asr_waveform_frontend import build_frontend, HOP, MEL_BINS
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

V8 = Path(__file__).resolve().parents[1]
CIRCUIT = V8 / "circuits/nemotron_streaming_asr.json"


def build(checkpoint, out):
    doc = json.loads(CIRCUIT.read_text())
    contract = doc["contract"]
    samples = contract["serving"]["max_frames"]
    rows = contract["chunk_rows"]
    if type(rows) is not int or rows != 7 or LEFT_CONTEXT % rows or samples != 448000:
        raise ValueError("unsupported chunk schedule")
    if digest(checkpoint / "tokenizer.json") != contract["tokenizer_sha256"]:
        raise ValueError("unexpected tokenizer")
    out.mkdir()
    session = Acoustic(checkpoint, out)
    graph, config = build_frontend(samples)
    ops = graph["block_types"]["block"]["body"]["ops"]
    # Preemphasize before padding. Padding raw samples would introduce a
    # spurious impulse immediately after the final sample.
    for name, body, ports in (
        ("emphasis", ops[:1], {"pcm", "preemphasized"}),
        ("features", ops[1:], set(graph["activation_buffers"]) - {"pcm"}),
    ):
        folder = out / name
        folder.mkdir()
        stage = dict(graph, native_entry=dict(graph["native_entry"], function="ck_" + name),
                     activation_buffers={k: v for k, v in graph["activation_buffers"].items() if k in ports},
                     activation_bindings={k: k for k in sorted(ports)})
        stage["block_types"]["block"]["body"]["ops"] = body
        if name == "features":
            body[2]["graph_slots"]["inputs"]["samples"] = "external:preemphasized"
        compile_checked_weight_graph(folder, stage, None, {}, source_config=config, plan_only=True)
    for past in range(0, LEFT_CONTEXT + 1, rows):
        folder = out / f"chunk{past}"
        folder.mkdir()
        graph, config, schema = build_acoustic(8 * rows - (7 if not past else 0), past, first=not past)
        graph["native_entry"]["function"] += f"_{past}"
        compile_checked_weight_graph(folder, graph, None, schema, source_config=config, plan_only=True)
    export(out, session, checkpoint, doc)



def metaspace_pieces(path, vocabulary):
    tokenizer = json.loads(path.read_text())
    decoder = tokenizer["decoder"]
    if decoder != {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True}:
        raise ValueError("unsupported tokenizer decoder")
    by_id = {i: token.replace(decoder["replacement"], " ")
             for token, i in tokenizer["model"]["vocab"].items()}
    for addition in tokenizer["added_tokens"]:
        if addition["special"] and 0 <= addition["id"] < vocabulary:
            by_id[addition["id"]] = ""
    if set(by_id) != set(range(vocabulary)) or any("\0" in piece for piece in by_id.values()):
        raise ValueError("unexpected token table")
    return [by_id[i] for i in range(vocabulary)]


def validate_contracts(graphs, doc):
    from version.v8.dsl_compiler.configuration import _expand_numerical_operations

    # The joint is the decision boundary of the composition. Bind the
    # published block to the exact circuit that produced the linked stage.
    for field in ("native_entry", "activation_buffers", "activation_bindings", "sequence", "block_types"):
        if doc[field] != graphs["joint"][field]:
            raise ValueError(f"joint circuit drift in {field}")
    required = doc["required_numerical_contracts"]
    observed = set()
    for stage, graph in graphs.items():
        rules = _expand_numerical_operations(graph)["required_numerical_contracts"]
        for name, rule in rules.items():
            if required.get(name) != rule:
                raise ValueError(f"unexpected numerical selection for {stage}.{name}")
            observed.add(name)
    if observed != set(required):
        raise ValueError("unused numerical declarations in RNNT composition")


def wav_bindings(frontend):
    registry = json.loads((V8 / "kernel_maps/KERNEL_REGISTRY.json").read_text())
    kernels = {row["id"]: row for row in registry["kernels"]}
    bindings = {}
    for slot, interface in (
        ("wav_parser", "wav_parse.audio_wav_parse_memory.v1"),
        ("wav_decoder", "wav_decode.audio_wav_decode_memory_pcm16_mono_f32.v1"),
    ):
        provider = kernels.get(frontend.get(slot))
        if not provider or provider.get("operation_interface") != interface:
            raise ValueError(f"invalid RNNT {slot} binding")
        bindings[slot] = provider["impl"]
    return bindings


def export(out, session, checkpoint, doc):
    model = out / "model"
    model.mkdir()
    decoder = session.decoder
    rows = doc["contract"]["chunk_rows"]
    samples = doc["contract"]["serving"]["max_frames"]
    stages = ["emphasis", "features", "predictor", "joint"]
    chunks = [f"chunk{i}" for i in range(0, LEFT_CONTEXT + 1, rows)]
    layouts, graphs, sources, code = {}, {}, set(), []
    for slot, impl in wav_bindings(doc["contract"]["audio_frontend"]).items():
        code.append(f"#define RUN_{slot} {impl['function']}")
        sources.update(V8.parents[1] / path for path in impl["sources"])
    for name in stages + chunks:
        folder = out / name
        layout = json.loads((folder / "layout.json").read_text())
        layouts[name] = layout["memory"]
        graphs[name] = json.loads((folder / "circuit.json").read_text())
        symbol = graphs[name]["native_entry"]["function"]
        code.append(f"extern int {symbol}(uint8_t *, size_t);")
        code.append(f"#define RUN_{name} {symbol}")
        code.append(f"#define SIZE_{name} {layout['memory']['arena']['total_size']}UL")
        identity = json.loads((folder / "build-identity.json").read_text())
        inputs = identity["identity_inputs"]
        if digest(folder / "generated.c") != inputs["generated_source_sha256"]:
            raise ValueError("generated source drift")
        sources.add(folder / "generated.c")
        for path, expected in inputs["source_sha256"].items():
            source = V8.parents[1] / path
            if digest(source) != expected:
                raise ValueError("provider source drift")
            sources.add(source)
        for source, dest in (("call.json", "lowered_prefill_call.json"), ("layout.json", "layout_prefill.json")):
            shutil.copyfile(folder / source, folder / dest)

    validate_contracts(graphs, doc)

    def offset(name, port):
        return offsets[name][port]

    offsets = {k: {v["name"]: v["abs_offset"] for v in m["activations"]["buffers"]}
               for k, m in layouts.items()}
    for name in stages:
        for port, pos in offsets[name].items():
            if port.isidentifier():
                code.append(f"#define A_{name}_{port} {pos}UL")
    sizes = [layouts[k]["arena"]["total_size"] for k in chunks]
    arena = max(sizes)
    if any(layouts[k]["weights"] != layouts[chunks[0]]["weights"] for k in chunks):
        raise ValueError("acoustic weights cannot be shared")
    with (model / "weights.bump").open("wb") as f:
        for item in layouts[chunks[0]]["weights"]["entries"]:
            value = session.weights[item["name"]]
            if value.nbytes != item["size"] or value.dtype.name != "float32":
                raise ValueError("invalid acoustic weight")
            f.seek(item["abs_offset"])
            f.write(value.tobytes())
        f.seek((arena + 63) & ~63)
        for name, component in (("predictor", decoder.predictor), ("joint", decoder.joint)):
            code.append(f"#define BASE_{name} {f.tell()}UL")
            f.write(component[1])
            f.seek((f.tell() + 63) & ~63)
        bias = {}
        for key, value in session.bias.items():
            bias[key] = f.tell()
            f.write(value.tobytes())
        code.append(f"#define TOTAL_BYTES {f.tell()}UL")
    for key, value in dict(ROWS=rows, WIDTH=WIDTH, BINS=MEL_BINS, HOP=HOP, LIMIT=samples,
                           BLANK=decoder.blank, SYMBOLS=decoder.max_symbols,
                           PWIDTH=decoder.bindings.predictor_width, VOCAB=decoder.bindings.vocabulary).items():
        code.append(f"#define {key} {value}")
    # Unroll the schedule at build time, including the transition into the
    # saturated cache. Only the last transition may be repeated indefinitely.
    plans = []
    for i, name in enumerate(chunks + chunks[-1:]):
        past = min(i * rows, LEFT_CONTEXT)
        prev = chunks[i-1]
        count = 8 * rows - (7 if not past else 0)
        copies = []

        def copy(dst, src, n, repeat=1, stride=0, skip=0, *, constant=False):
            origin = bias[src] if constant else offset(prev, src)
            target = offset(name, dst)
            if (target + 4*n*repeat > sizes[min(i, len(sizes)-1)] or
                    (not constant and origin + 4*(skip + (repeat-1)*stride + n) > sizes[i-1])):
                raise ValueError("state transfer outside arena")
            copies.append(f"{{{target}UL,{origin+4*skip}UL,{4*n},{repeat},{4*stride},{int(constant)}}}")

        if past:
            for j, port in enumerate(("mel", "stage0", "stage1")):
                channels, length, bins = graphs[prev]["activation_buffers"][port]["shape"]
                copy(f"history{j}", port, bins, channels, length*bins, (length-1)*bins)
        for layer in range(LAYERS):
            prefix = f"l{layer}."
            for key in ("content_bias", "position_bias"):
                copy(prefix + key, prefix + key, WIDTH, constant=True)
            if past:
                copy(prefix+"conv_history", prefix+"conv_pad", TAPS-1, WIDTH, TAPS-1+rows, rows)
                for key in ("key", "value"):
                    src = prefix + (key[0] if i == 1 else key)
                    length = graphs[prev]["activation_buffers"][src]["shape"][0]
                    copy(prefix+key+"_history", src, past*WIDTH, skip=(length-past)*WIDTH)
        code.append(f"static const Transfer moves{i}[] = {{\n" + ",\n".join(copies) + "};")
        ranges = attention_ranges(i*rows, past, rows, rows-1).flatten()
        positions = range(past+rows-1, -past-rows, -1)
        for kind, typ, values in (("ranges", "int32_t", ranges), ("positions", "float", positions)):
            code.append(f"static const {typ} {kind}{i}[] = {{" + ",".join(map(str, values)) + "};")
        fields = [f"RUN_{name}", f"SIZE_{name}", str(count)]
        fields.extend(str(offset(name, port))+"UL" for port in ("mel", "output", "ranges", "positions"))
        fields.extend([f"moves{i}", str(len(copies)), f"ranges{i}", f"positions{i}", str(len(positions))])
        plans.append("{" + ",".join(fields) + "}")
    code.append("static const Step steps[] = {\n" + ",\n".join(plans) + "};")
    pieces = []
    for piece in metaspace_pieces(checkpoint / "tokenizer.json", decoder.bindings.vocabulary):
        if len(piece.encode()) > 63:
            raise ValueError("token exceeds transducer output bound")
        pieces.append('"' + ''.join(f'\\{v:03o}' for v in piece.encode()) + '"')
    code.append("static const char *const pieces[] = {\n" + ",\n".join(pieces) + "};")
    (out / "schedule.h").write_text("\n".join(code) + "\n")
    (model / "config.json").write_text(json.dumps(dict(model_type=doc["name"],
        artifact_scope="audio_transducer", audio_sample_rate=doc["contract"]["serving"]["sample_rate"])))
    (model / "weights_manifest.map").write_text(json.dumps(dict(
        circuit_sha256=digest(CIRCUIT), weights_sha256=digest(model / "weights.bump"))))
    # Link the checked translation units together once. Loading an independent
    # runtime per chunk geometry multiplies the worker thread budget.
    exports = out / "model.map"
    exports.write_text("{ global: ck_model_*; audio_resample_windowed_sinc_f32; local: *; };\n")
    flags = ["-march=x86-64"] if platform.machine() == "x86_64" else []
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    "-ffunction-sections", "-fdata-sections", "-ffp-contract=off", *flags,
                    "-I", out, "-I", V8.parents[1] / "include", V8 / "src/ck_chunked_rnnt_v8.c",
                    *sorted(sources), "-Wl,--version-script=" + str(exports),
                    "-Wl,--gc-sections", "-Wl,--no-undefined", "-lm", "-lpthread", "-ldl",
                    "-o", model / "libmodel.so"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.checkpoint, args.out)
