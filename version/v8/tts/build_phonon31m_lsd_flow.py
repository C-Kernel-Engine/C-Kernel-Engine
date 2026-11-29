"""Declare the single-step released Phonon flow sampler."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_flow(rows, *, width=512, condition_width=512, latent_width=32, frequency_width=128, layers=6):
    if any(type(n) is not int or n < 1 for n in (rows, width, condition_width, latent_width, frequency_width, layers)):
        raise ValueError("expected positive flow dimensions")
    graph = projection_graph(rows, latent_width, width)
    graph["name"] = "phonon31m_lsd_flow"
    graph["native_entry"]["function"] = "ck_phonon31m_lsd_flow"
    buffers = {"noise": [rows, latent_width], "condition": [rows, condition_width],
               "start": [rows], "end": [rows]}
    weights, ops = {}, []
    elements = rows * width

    def op(name, kind, provider, sources, channels, params, refs=None):
        buffers[name] = [rows, channels]
        node = {"id": name, "op": kind, "kernel": provider, "returns_status": True,
                "graph_slots": {"inputs": sources, "outputs": {"output": name}}, "params": params}
        if refs:
            node["weight_refs"] = refs
        ops.append(node)
        return name

    def project(name, source, stem, inp=width, out=width):
        weights[stem + ".weight"] = ([out, inp], "F32")
        weights[stem + ".bias"] = ([out], "F32")
        ops.append(linear(name, source, name, inp, out, rows, stem))
        buffers[name] = [rows, out]
        return name

    def activate(name, source):
        return op(name, "silu_strided_checked", "silu_strided_f32_checked", {"input": source}, width,
                  {"R": rows, "C": width, "call_constants": {
                      "silu_input_elements": elements, "silu_input_stride": width,
                      "silu_output_elements": elements, "silu_output_stride": width,
                      "silu_rows": rows, "silu_columns": width,
                  }})

    def norm(name, source, stem):
        gamma, beta = stem + ".weight", stem + ".bias"
        weights[gamma] = weights[beta] = ([width], "F32")
        scratch = rows * (width + 2)
        return op(name, "layernorm", "layernorm_rows_checked_param_epsilon_f32", {"input": source}, width,
                  {"M": rows, "C": width, "Q": scratch, "epsilon": 1e-6, "call_constants": {
                      "norm_input_elements": elements, "norm_input_stride": width,
                      "norm_gamma_elements": width, "norm_beta_elements": width,
                      "norm_output_elements": elements, "norm_output_stride": width,
                      "norm_scratch_elements": scratch, "norm_rows": rows, "norm_channels": width,
                  }}, {"gamma": gamma, "beta": beta})

    def add(name, a, b, channels):
        count = rows * channels
        return op(name, "add_rows_checked", "add_rows_checked_f32", {"left": a, "right": b}, channels,
                  {"N": count, "call_constants": {"left_elements": count, "right_elements": count,
                                                  "output_elements": count, "elements": count}})

    def multiply_add(name, value, factor, addend, offset):
        return op(name, "multiply_add_rows_checked", "multiply_add_rows_checked_f32",
                  {"input": value, "factor": factor, "addend": addend}, width,
                  {"N": elements, "factor_offset": offset, "call_constants": {
                      "input_elements": elements, "factor_elements": elements, "addend_elements": elements,
                      "output_elements": elements, "elements": elements,
                  }})

    def timestep(index, times):
        prefix = f"time{index}"
        stem = f"time_embed.{index}"
        freq = stem + ".freqs"
        weights[freq] = ([frequency_width], "F32")
        waves = op(prefix + "_waves", "sinusoidal_features_checked", "sinusoidal_features_f32_checked",
                   {"positions": "external:" + times}, 2 * frequency_width,
                   {"R": rows, "C": frequency_width, "scale": 1.0, "call_constants": {
                       "sinusoid_position_elements": rows, "sinusoid_frequency_elements": frequency_width,
                       "sinusoid_output_elements": rows * 2 * frequency_width, "sinusoid_rows": rows,
                       "sinusoid_columns": frequency_width,
                   }}, {"frequencies": freq})
        expanded = project(prefix + "_expand", waves, stem + ".mlp.0", inp=2 * frequency_width)
        narrowed = project(prefix + "_project", activate(prefix + "_silu", expanded), stem + ".mlp.2")
        alpha = stem + ".mlp.3.alpha"
        weights[alpha] = ([width], "F32")
        return op(prefix + "_norm", "rmsnorm_rows_checked", "rmsnorm_rows_checked_f32",
                  {"input": narrowed}, width, {"R": rows, "C": width, "eps": 1e-5, "call_constants": {
                      "input_elements": elements, "input_stride": width, "gamma_elements": width,
                      "output_elements": elements, "output_stride": width, "rows": rows, "width": width,
                  }}, {"gamma": alpha})

    time0, time1 = timestep(0, "start"), timestep(1, "end")
    average = op("time", "audio_scaled_sum_strided_checked", "audio_scaled_sum_strided_f32_checked",
                 {"left": time0, "right": time1}, width, {"R": rows, "C": width, "scale": 0.5,
                      "call_constants": {"sum_left_elements": elements, "sum_right_elements": elements,
                          "sum_output_elements": elements, "sum_left_stride": width, "sum_right_stride": width,
                          "sum_output_stride": width, "sum_rows": rows, "sum_columns": width}})
    condition = project("condition_project", "external:condition", "cond_embed", inp=condition_width)
    conditioning = activate("conditioning", add("condition_time", condition, average, width))
    hidden = project("input_project", "external:noise", "input_proj", inp=latent_width)
    for index in range(layers + 1):
        final = index == layers
        prefix = f"r{index}_"
        stem = "final_layer" if final else f"res_blocks.{index}"
        shift = project(prefix + "shift", conditioning, stem + ".shift")
        scale = project(prefix + "scale", conditioning, stem + ".scale")
        normalized = norm(prefix + "norm", hidden, "constant.final_norm" if final else stem + ".in_ln")
        modulated = multiply_add(prefix + "modulated", normalized, scale, shift, 1.0)
        if final:
            velocity = project("velocity", modulated, stem + ".linear", out=latent_width)
            add("output", "external:noise", velocity, latent_width)
        else:
            gate = project(prefix + "gate", conditioning, stem + ".gate")
            branch = project(prefix + "expand", modulated, stem + ".mlp.0")
            branch = project(prefix + "project", activate(prefix + "silu", branch), stem + ".mlp.2")
            hidden = multiply_add(prefix + "residual", branch, gate, hidden, 0.0)

    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in buffers.items()}
    graph["activation_bindings"] = {name: name for name in buffers}
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": width, "context_length": rows, "max_seq_len": rows}
    return graph, config, weights


def build_flow_to_pcm(frames):
    from version.v8.tts.build_phonon31m_seanet_waveform import build_from_latents

    flow, _, flow_weights = build_flow(frames)
    graph, config, codec_weights = build_from_latents(frames)
    graph["name"] = "phonon31m_lsd_to_pcm"
    graph["native_entry"]["function"] = "ck_phonon31m_lsd_to_pcm"
    flow_buffers = flow["activation_buffers"]
    external = {"noise", "condition", "start", "end"}
    names = {name: name if name in external else "flow_" + name for name in flow_buffers}
    names["output"] = "sampled_latents"
    graph["activation_buffers"].pop("latents")
    graph["activation_buffers"].update({names[name]: spec for name, spec in flow_buffers.items()})
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    upstream = flow["block_types"]["block"]["body"]["ops"]
    for node in upstream:
        node["id"] = "flow_" + node["id"]
        slots = node["graph_slots"]
        slots["inputs"] = {port: source if source.startswith("external:") else names[source]
                           for port, source in slots["inputs"].items()}
        slots["outputs"] = {port: names[name] for port, name in slots["outputs"].items()}
    downstream = graph["block_types"]["block"]["body"]["ops"]
    for node in downstream:
        for port, source in node["graph_slots"]["inputs"].items():
            if source == "external:latents":
                node["graph_slots"]["inputs"][port] = "sampled_latents"
    downstream[:0] = upstream
    return graph, config, flow_weights, codec_weights
