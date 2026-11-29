"""Author bounded fresh-prefill Inkling Decision BF16 decoder layers."""

from copy import deepcopy
from math import prod

from version.v8.decision.build_inkling_decision_bf16_first_layer import build_circuit as first_layer
from version.v8.scripts.build_inkling2_cross_pass_v8 import append_cross_pass_controls
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows, *, layers=2, **geometry):
    if type(layers) is not int or not 1 <= layers <= 5:
        raise ValueError("the sliding prefix contains one to five layers")
    backbone = PrefillBackbone(rows, **geometry)
    for layer in range(1, layers):
        backbone.append(layer)
    return backbone.finish("sliding_prefix")


class PrefillBackbone:
    def __init__(self, rows, **geometry):
        self.graph, self.config, self.weights = first_layer(rows, **geometry)
        self.ops = self.graph["block_types"]["block"]["body"]["ops"]
        self.fragment = {op["id"]: op for op in self.ops}
        self.buffers = dict(self.graph["activation_buffers"])
        self.dtypes = dict(self.config["activation_buffer_dtypes"])
        self.schema = dict(self.weights)
        self.rows = rows
        self.width = self.config["embed_dim"]
        self.count = rows * self.width
        self.current = "first_layer_output"
        self.bank = "first_block_state"
        self.states = 1

    def buffer(self, name, shape, dtype):
        self.graph["activation_buffers"][name] = {"shape": shape}
        self.graph["activation_bindings"][name] = name
        self.config["activation_buffer_dtypes"][name] = dtype
        return name

    def convert(self, name, source, shape, dtype):
        self.ops.append(bf16_conversion(name, source, self.buffer(name, shape, dtype), prod(shape), dtype))
        return name

    def depth_mix(self, output, current, weight):
        node = deepcopy(self.fragment["expert_depth_mix"])
        node.update(id=output, weight_refs={"query": weight},
                    graph_slots={"inputs": {"bank": self.bank, "current": current},
                                 "outputs": {"output": output}})
        node["params"]["S"] = self.states
        node["params"]["call_constants"].update(states=self.states, bank_elements=self.count * self.states)
        self.weights[weight] = ([self.width], "F32")
        return node

    def norm(self, name, source, weight, output):
        node = deepcopy(self.fragment["expert_norm"])
        node.update(id=name, weight_refs={"gamma": weight},
                    graph_slots={"inputs": {"input": source}, "outputs": {"output": output}})
        self.weights[weight] = ([self.width], "F32")
        self.ops.append(node)

    def add_bank(self, name, incoming):
        left_width = self.states * self.width
        right_width = self.width
        width = left_width + right_width
        self.states += 1
        output = self.buffer(name, [self.rows, self.states, self.width], "fp32")
        kind = "concat_feature_rows_checked"
        self.ops.append({
            "id": output, "op": kind, "kernel": kind + "_f32", "returns_status": True,
            "graph_slots": {"inputs": {"left": self.bank, "right": incoming}, "outputs": {"output": output}},
            "params": {"R": self.rows, "L": left_width, "C": right_width, "J": width,
                       "call_constants": {"rows": self.rows, "left_width": left_width, "right_width": right_width,
                                          "width": width, "left_elements": self.rows * left_width,
                                          "right_elements": self.count, "output_elements": self.rows * width}},
        })
        self.bank = output

    def log_scale(self, name, source, floor, alpha):
        shape = self.graph["activation_buffers"][source]["shape"]
        channels = prod(shape[1:])
        elements = self.rows * channels
        wide = self.convert(name + "_wide", source, shape, "fp32")
        scaled = self.buffer(name + "_scaled", shape, "fp32")
        kind = "log_position_scale_rows_checked"
        self.ops.append({
            "id": scaled, "op": kind, "kernel": kind + "_f32", "returns_status": True,
            "graph_slots": {"inputs": {"input": wide}, "outputs": {"output": scaled}},
            "params": {"R": self.rows, "C": channels, "alpha": alpha,
                       "call_constants": {"rows": self.rows, "width": channels, "position": 0, "floor": floor,
                                          "input_elements": elements, "output_elements": elements}},
        })
        return self.convert(name, scaled, shape, "bf16")

    def dynamic_conv(self, node, prefix, weight_prefix, branch, normalized):
        dimensions = node["params"]
        heads = self.buffers[branch + "_ready"]["shape"][0]
        taps = dimensions["K"]
        channels = heads * taps
        name = prefix + branch + "_dynamic"
        output = self.buffer(name, [self.rows, channels], "bf16")
        weight = weight_prefix + branch + "_dynamic.weight"
        project = projection_graph(self.rows, self.width, channels)["block_types"]["block"]["body"]["ops"][0]
        project.update(id=name, weight_refs={"weight": weight},
                       graph_slots={"inputs": {"input": normalized}, "outputs": {"output": output}})
        self.weights[weight] = ([channels, self.width], "BF16")
        self.ops.append(project)
        dynamic = self.convert(name + "_wide", output, [self.rows, channels], "fp32")
        kind = "causal_dynamic_depthwise_residual_checked"
        node.update(op=kind, kernel=kind + "_f32")
        node["graph_slots"]["inputs"]["dynamic"] = dynamic
        dimensions.update(A=channels, KV=heads)
        dimensions["call_constants"].update(heads=heads, dynamic_width=channels,
                                           dynamic_elements=self.rows * channels)

    def control(self, prefix, layer, source, branch, message):
        bank, previous, rank = message
        previous_ops, shapes = [], {}
        output = append_cross_pass_controls(
            previous_ops, shapes, tokens=self.rows, width=self.width, rank=rank, states=1, layer=layer,
            bank=bank, previous=previous, attention_input=source, ffn_input=source, ports=(branch,), prefix=prefix,
        )[branch]
        for name, shape in shapes.items():
            self.buffer(name, shape, "fp32")
        for node in previous_ops:
            for port, name in node.get("weight_refs", {}).items():
                p = node["params"]
                self.weights[name] = ([p["C"]], "F32") if port == "query" else ([p["N"], p["K"]], "F32")
            if node["id"] == prefix + branch + "_down":
                width = self.width * 2
                source = self.convert(node["id"] + "_input", node["graph_slots"]["inputs"]["input"],
                                      [self.rows, width], "bf16")
                stored = self.buffer(node["id"] + "_bf16", [self.rows, rank], "bf16")
                project = projection_graph(self.rows, width, rank)["block_types"]["block"]["body"]["ops"][0]
                project.update(id=stored, weight_refs=node["weight_refs"],
                               graph_slots={"inputs": {"input": source}, "outputs": {"output": stored}})
                self.weights[node["weight_refs"]["weight"]] = ([rank, width], "BF16")
                self.ops.append(project)
                self.ops.append(bf16_conversion(node["id"], stored, node["id"], self.rows * rank, "fp32"))
            else:
                self.ops.append(node)
        return output

    def append(self, layer, *, full=False, boundary=False, log_floor=8192, log_alpha=0.1,
               slot=None, message=None):
        weight_prefix = f"layer{layer}."
        prefix = weight_prefix if slot is None or slot == layer else f"slot{slot}."
        shape = [self.rows, self.width]
        bindings = {}
        for name, spec in self.buffers.items():
            if name in {"ids", "input", "embedded", "first_block_state"}:
                continue
            port = bindings[name] = self.buffer(prefix + name, spec["shape"], self.dtypes[name])
            self.graph["activation_buffers"][port].update(spec)

        def bind(source):
            origin, _, value = source.rpartition(":")
            return (origin + ":" if origin else "") + bindings[value]

        incoming = self.convert(prefix + "prior_residual", self.current, shape, "fp32")
        branches = ("q", "k", "v") if full or message is not None else ("q",)
        normalized = {}
        shared_mix = None
        for branch in branches:
            suffix = "_" + branch if full else ""
            if shared_mix is None or full:
                mixed = self.buffer(prefix + "attention_depth_mix" + suffix, shape, "fp32")
                self.ops.append(self.depth_mix(mixed, incoming, weight_prefix + "attn_res_query" + suffix + ".weight"))
                shared_mix = mixed
            mixed = shared_mix
            if message is not None:
                mixed = self.control(prefix + "loop_", layer, mixed, branch, message)
            norm_suffix = "_" + branch if len(branches) > 1 else ""
            wide = self.buffer(prefix + "attention_norm_wide" + norm_suffix, shape, "fp32")
            self.norm(wide, mixed, weight_prefix + "input_layernorm" + suffix + ".weight", wide)
            target = bindings["normalized"] + (norm_suffix if branch != "q" else "")
            self.buffer(target, shape, "bf16")
            self.ops.append(bf16_conversion(prefix + "normalize" + norm_suffix, wide, target, self.count, "bf16"))
            normalized[branch] = target

        for name, spec in self.schema.items():
            if name not in {"embed.weight", "embed_norm.weight", "input_layernorm.weight"}:
                self.weights[weight_prefix + name] = spec

        scaled_q = scaled_relative = None
        for name, op in self.fragment.items():
            if name in {"token_lookup", "embedding_norm", "normalize", "first_block_state"}:
                continue
            if name == "expert_depth_mix":
                if boundary:
                    self.add_bank(prefix + "depth_bank", incoming)
                self.ops.append(self.depth_mix(bindings[name], bindings["attention_residual"],
                                               weight_prefix + "ffn_res_query.weight"))
                continue
            node = deepcopy(op)
            node["id"] = prefix + name
            slots = node["graph_slots"]
            node["graph_slots"] = {side: {role: bind(value) for role, value in ports.items()}
                                   for side, ports in slots.items()}
            if "weight_refs" in node:
                node["weight_refs"] = {role: weight_prefix + key for role, key in node["weight_refs"].items()}
            inputs = node["graph_slots"]["inputs"]
            if name == "expert_norm" and message is not None:
                inputs["input"] = self.control(prefix + "loop_", layer, inputs["input"], "ffn", message)
            if name in ("k", "v") and name in normalized:
                inputs["input"] = normalized[name]
            if full:
                if name in ("k_conv_fp32", "v_conv_fp32"):
                    branch = name[0]
                    self.dynamic_conv(node, prefix, weight_prefix, branch, normalized[branch])
                elif name == "relative_logits":
                    inputs["input"] = scaled_relative
                elif name == "attention_context":
                    inputs["query"] = scaled_q
                    node["params"]["call_constants"]["window"] = 0
            self.ops.append(node)
            if full and name == "q_clip":
                scaled_q = self.log_scale(prefix + "q_log_position", bindings[name], log_floor, log_alpha)
            if full and name == "relative_clip":
                scaled_relative = self.log_scale(prefix + "relative_log_position", bindings[name], log_floor, log_alpha)
            if name == "attention_residual" and not boundary:
                contribution = self.buffer(prefix + "attention_contribution", shape, "fp32")
                node["id"] = contribution
                node["graph_slots"]["outputs"]["out"] = contribution
                add = deepcopy(self.fragment["first_layer_output_wide"])
                result = bindings["attention_residual"]
                add.update(id=result, graph_slots={"inputs": {"left": incoming, "right": contribution},
                                                   "outputs": {"output": result}})
                self.ops.append(add)
        self.current = bindings["first_layer_output"]

    def finish(self, name):
        self.graph["name"] = "inkling_decision_bf16_" + name
        self.graph["native_entry"]["function"] = "ck_" + self.graph["name"]
        return self.graph, self.config, self.weights
