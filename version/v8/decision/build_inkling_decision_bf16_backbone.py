"""Author a fixed-depth fresh-prefill Inkling Decision BF16 backbone."""

from version.v8.decision.build_inkling_decision_bf16_sliding_prefix import PrefillBackbone
from version.v8.decision.build_inkling_decision_bf16_scratchpad import append_scratchpad
from version.v8.scripts.audit_inkling2_mini_v8 import text_schedule


def build_circuit(rows, model, *, passes, scratchpad_inner=None):
    if scratchpad_inner is not None and (type(scratchpad_inner) is not int or not 1 <= scratchpad_inner <= 8192):
        raise ValueError("unsupported scratchpad inner dimension")
    loop = model["loop_config"]
    if type(passes) is not int or not 1 <= passes <= 3:
        raise ValueError("expected one to three fixed passes")
    if (model["num_attention_heads"], model["num_key_value_heads"], model["head_dim"]) != (
            model["swa_num_attention_heads"], model["swa_num_key_value_heads"], model["swa_head_dim"]):
        raise ValueError("this checkpoint path requires equal full and sliding head geometry")
    if model["rel_extent"] != model["sliding_window_size"] or model["rms_norm_eps"] != 1e-6:
        raise ValueError("unsupported position bank or normalization geometry")
    default = dict(model)
    default["loop_config"] = dict(loop, num_passes=max(2, passes))
    schedule = [item for item in text_schedule(default)
                if item["loop_pass"] is None or item["loop_pass"] < passes]
    block = model["n_layers_per_attn_res_block"]
    start, end = loop["core_start"], loop["core_end"]
    if not block or end - start != 2 * block or schedule[0]["attention"] != "sliding":
        raise ValueError("expected two core blocks and first-layer sliding attention")
    engine = PrefillBackbone(
        rows, vocabulary=model["vocab_size"], width=model["hidden_size"],
        heads=model["num_attention_heads"], kv_heads=model["num_key_value_heads"], head_dim=model["head_dim"],
        relative_dim=model["d_rel"], band=model["rel_extent"], window=model["sliding_window_size"],
        experts=model["n_routed_experts"], top_k=model["num_experts_per_tok"], inner=model["moe_intermediate_size"],
        taps=model["conv_kernel_size"], gate_cap=model["mlp_gate_softcap"], up_cap=model["mlp_up_softcap"],
        route_scale=model.get("route_scale", 8.0),
        query_clip=model["qk_l2_clip_threshold"], key_clip=model["qk_l2_clip_threshold"],
        relative_clip=model["rel_l2_clip_threshold"],
    )
    shape = [rows, engine.width]
    core_begin = None
    previous_bank = None
    message = None
    for item in schedule[1:]:
        layer, slot, pass_index = item["weight_layer"], item["state_slot"], item["loop_pass"]
        if layer == start:
            if pass_index == 0:
                core_begin = (engine.current, engine.bank, engine.states)
            else:
                previous = engine.convert(f"slot{slot}.prior_pass_output", engine.current, shape, "fp32")
                message = (previous_bank, previous, loop["gate_rank"])
                engine.current, engine.bank, engine.states = core_begin
        if layer == start + block:
            previous_bank = engine.convert(f"slot{slot}.message_bank", engine.current,
                                           [rows, 1, engine.width], "fp32")
        engine.append(
            layer, full=item["attention"] == "full", boundary=layer % block == 0,
            log_floor=model["log_scaling_n_floor"], log_alpha=model["log_scaling_alpha"], slot=slot,
            message=message if item["takes_prior_pass_message"] else None,
        )
        if pass_index is not None and scratchpad_inner is not None:
            append_scratchpad(engine, layer=layer - start, pass_index=pass_index, slot=slot, inner=scratchpad_inner)

    current = engine.convert("final_current_wide", engine.current, shape, "fp32")
    mixed = engine.buffer("final_depth_mix", shape, "fp32")
    engine.ops.append(engine.depth_mix(mixed, current, "final.query"))
    wide = engine.buffer("final_norm_wide", shape, "fp32")
    engine.norm(wide, mixed, "final.norm", wide)
    if scratchpad_inner is None:
        last = engine.convert("final_hidden", wide, shape, "bf16")
        engine.convert("final_hidden_f32", last, shape, "fp32")
    graph_output = "final_hidden_f32" if scratchpad_inner is None else wide
    graph, config, weights = engine.finish("backbone")
    graph["contract"]["runtime_invariants"].update(layer_schedule=schedule, hidden_output=graph_output)
    return graph, config, weights
