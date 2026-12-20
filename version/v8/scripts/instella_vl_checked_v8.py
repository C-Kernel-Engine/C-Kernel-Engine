"""Checked generated CLIP block and projector used by Instella-VL bring-up."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def clip_block(rows=577, width=1024, heads=16, inner=4096):
    if any(type(n) is not int or n <= 0 for n in (rows, width, heads, inner)) or width % heads:
        raise ValueError("invalid CLIP block geometry")
    g = Graph("instella_clip_block", rows, width, heads, inner)
    g.norm("norm1", "external:input", width, "layer_norm1")
    for port in ("q", "k", "v"):
        g.project(port, "norm1", width, width, f"self_attn.{port}_proj")
    count, scratch = rows * width, rows * (width + 1)
    g.op("context", "attention_cross_token_major_checked", "attention_cross_token_major_checked_f32",
         {"query": "q", "key": "k", "value": "v"}, width,
         {"query_elements": count, "key_elements": count, "value_elements": count,
          "output_elements": count, "scratch_elements": scratch, "query_tokens": rows,
          "memory_tokens": rows, "heads": heads, "head_dim": width // heads},
         Q=rows, S=rows, H=heads, D=width // heads, X=scratch)
    g.project("attention_out", "context", width, width, "self_attn.out_proj")
    g.add("attention_residual", "external:input", "attention_out", width)
    g.norm("norm2", "attention_residual", width, "layer_norm2")
    g.project("mlp_hidden", "norm2", width, inner, "mlp.fc1")
    count = rows * inner
    g.op("quick_gelu_scaled", "channel_scale_rows_checked", "channel_scale_rows_checked_f32",
         {"input": "mlp_hidden"}, inner, {
             "input_elements": count, "input_stride": inner, "scale_elements": inner,
             "output_elements": count, "output_stride": inner, "rows": rows, "channels": inner,
         }, refs={"scale": g.weight("quick_gelu_scale", inner)}, R=rows, C=inner)
    g.op("quick_gelu", "sigmoid_gate_rows_checked", "sigmoid_gate_rows_checked_f32",
         {"input": "mlp_hidden", "gate": "quick_gelu_scaled"}, inner,
         {"input_elements": count, "gate_elements": count, "output_elements": count, "elements": count},
         N=count)
    g.project("mlp_output", "quick_gelu", inner, width, "mlp.fc2")
    g.add("result", "attention_residual", "mlp_output", width)
    return g.finish()


def projector(rows=576, width=1024, output_width=2048):
    g = Graph("instella_clip_projector", rows, width, 1, output_width)
    g.project("hidden", "external:input", width, output_width, "0")
    count = rows * output_width
    g.op("activated", "gelu", "gelu_rows_erf_checked_f32", {"input": "hidden"},
         output_width, {"gelu_input_elements": count, "gelu_input_stride": output_width,
                        "gelu_output_elements": count, "gelu_output_stride": output_width,
                        "gelu_scratch_elements": count, "gelu_rows": rows,
                        "gelu_channels": output_width}, M=rows, C=output_width, Q=count)
    g.project("result", "activated", output_width, output_width, "2")
    return g.finish()


def patch_projection(rows=576, patch_width=588, width=1024):
    g = Graph("instella_clip_patch", rows, patch_width, 1, width)
    op = linear("result", "external:input", "result", patch_width, width, rows, "patch")
    op.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
              weight_refs={"weight": g.weight("patch.weight", width, patch_width)})
    del op["params"]["call_constants"]["linear_bias_elements"]
    g.buffers["result"] = {"shape": [rows, width]}
    g.ops.append(op)
    return g.finish()


def input_norm(rows=577, width=1024):
    g = Graph("instella_clip_input_norm", rows, width, 1, width)
    g.buffers["position"] = {"shape": [rows, width]}
    g.add("positioned", "external:input", "external:position", width)
    g.norm("result", "positioned", width, "pre_layrnorm")
    return g.finish()


class CompiledClipStage:
    def __init__(self, directory, graph, initial_weights, *, openmp=False):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        self.graph = graph
        self.run, self.arena, self.view, self.library = compile_checked_weight_graph(
            directory, graph.circuit, initial_weights, graph.weights, openmp=openmp)
        layout = json.loads((directory / "layout.json").read_text())
        self.weights = {slot["name"]: slot["abs_offset"]
                        for slot in layout["memory"]["weights"]["entries"]}

    def load(self, weights):
        if weights.keys() != self.graph.weights.keys():
            raise ValueError("CLIP stage weight keys differ from the compiled circuit")
        for name, (shape, _) in self.graph.weights.items():
            value = weights[name]
            if value.dtype != np.float32 or tuple(shape) != value.shape:
                raise ValueError(f"CLIP stage weight properties changed: {name}")
        for name, (shape, _) in self.graph.weights.items():
            value = weights[name]
            np.ndarray(shape, np.float32, buffer=self.arena, offset=self.weights[name])[:] = value

    def __call__(self, data, *, position=None):
        inputs = {"input": data}
        if "position" in self.graph.buffers:
            inputs["position"] = position
        elif position is not None:
            raise ValueError("CLIP stage does not accept a position input")
        for name, value in inputs.items():
            target = self.view(name)
            if value is None or target.shape != value.shape or value.dtype != np.float32:
                raise ValueError(f"CLIP {name} does not match generated arena")
            target[:] = value
        status = self.run(self.arena, len(self.arena))
        if status != 0:
            raise RuntimeError(f"generated CLIP stage failed with status {status}")
        return self.view("result").copy()


def build_request(
    directory, stages, kernels, tiles, positions, load_block, before, after, constants
):
    """Emit a self-contained CPU replay for a single preprocessed image and prompt."""
    import shutil
    import subprocess
    from replay_f16_patch_projection_v8 import patch_rows

    if not before or not after or any(not 0 <= i < 50282 for i in before + after):
        raise ValueError("invalid decoder input IDs")
    header = ["#include <stdint.h>", "static uint8_t *data;"]
    for key, value in constants.items():
        header.append(f"#define {key} {int(value)}")
    for name, ids in (("before", before), ("after", after)):
        header.append(
            "static const int " + name + "[]={" + ",".join(map(str, ids)) + "};"
        )
    libs = []
    with (directory / "request.bin").open("wb") as binary:

        def put(key, array):
            binary.write(bytes(-binary.tell() % 64))
            header.append(f"#define {key} ((float *)(data+{binary.tell()}ULL))")
            binary.write(memoryview(array).cast("B"))

        stages["input_norm"].view("position")[:] = positions
        for name, stage in stages.items():
            key = name.upper()
            put(key + "_DATA", stage.arena)
            size = len(stage.arena)
            header.extend(
                [
                    f"#define {key}_SIZE {size}ULL",
                    f"#define {key}_ARENA ((uint8_t *){key}_DATA)",
                    f"int {stage.run.__name__}(uint8_t *,size_t);",
                ]
            )
            for port in ("input", "result"):
                offset = (
                    stage.view(port).ctypes.data
                    - np.frombuffer(stage.arena, np.uint8).ctypes.data
                )
                base = "arena" if name == "block" else key + "_ARENA"
                header.append(
                    f"#define {key}_{port.upper()} ((float *)({base}+{offset}ULL))"
                )
            if name == "block":
                for layer in range(1, 23):
                    stage.load(load_block(layer))
                    binary.write(memoryview(stage.arena).cast("B"))
            shutil.copyfile(
                directory / name / "generated.so", directory / (name + ".so")
            )
            libs.append("-l:" + name + ".so")
        put("PATCHES", np.stack([patch_rows(tile[None], 14, 14) for tile in tiles]))
        put(
            "CLS",
            kernels.weight(
                "model.vision_tower.vision_tower.vision_model.embeddings.class_embedding",
                (1024,),
            ),
        )
        put("NEWLINE", kernels.weight("model.image_newline", (2048,)))
        put("EMBED", kernels.weight("model.embed_tokens.weight", (50282, 2048)))
        put("DECODER", b"")
        for layer in range(16):
            for op, shape in decoder_matrices():
                weight = kernels.weight(f"model.layers.{layer}.{op}.weight", shape)
                binary.write(memoryview(weight).cast("B"))
        header.append(f"#define REQUEST_SIZE {binary.tell()}ULL")
    (directory / "request.h").write_text("\n".join(header) + "\n")
    shutil.copyfile(
        Path(__file__).with_name("instella_vl_standalone.c.in"), directory / "main.c"
    )
    shutil.copyfile(kernels.engine, directory / "libckernel_engine.so")
    subprocess.run(
        [
            "cc",
            "-std=gnu11",
            "-Wall",
            "-Werror",
            "-O2",
            "-I",
            str(ROOT / "include"),
            "main.c",
            "-L.",
            *libs,
            "-lckernel_engine",
            "-Wl,-rpath,$ORIGIN",
            "-lm",
            "-o",
            "instella",
        ],
        check=True,
        cwd=directory,
    )


def decoder_matrices():
    for port in ("q", "k", "v", "o"):
        yield f"self_attn.{port}_proj", (2048, 2048)
    for port in ("gate", "up"):
        yield f"mlp.{port}_proj", (8192, 2048)
    yield "mlp.down_proj", (2048, 8192)
