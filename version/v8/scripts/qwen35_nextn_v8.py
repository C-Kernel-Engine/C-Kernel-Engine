"""Qwen NextN ingress using the existing checked compiler and packed projection."""

import math
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, execution_port


def nextn_ingress(rows, width, epsilon):
    """Consume selected token embeddings and post-final-norm target hidden states."""
    if type(rows) is not int or rows < 1 or type(width) is not int or width < 1 or width % 16:
        raise ValueError("Q8_0 needs positive rows and a joined width divisible by 32")
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("invalid normalization epsilon")
    g = Graph("qwen35_nextn_ingress", rows, width, 1, 2 * width)
    del g.buffers["input"]
    elements = rows * width
    for source, role in (("embedding", "enorm"), ("hidden", "hnorm")):
        g.buffers[source] = {"shape": [rows, width]}
        g.op(
            role,
            "rmsnorm_rows_checked",
            "rmsnorm_rows_checked_f32",
            {"input": "external:" + source},
            width,
            {
                "input_elements": elements,
                "input_stride": width,
                "gamma_elements": width,
                "output_elements": elements,
                "output_stride": width,
                "rows": rows,
                "width": width,
            },
            refs={"gamma": g.weight("nextn." + role, width)},
            R=rows,
            C=width,
            eps=epsilon,
        )
    g.op(
        "joined",
        "concat_feature_rows_checked",
        "concat_feature_rows_checked_f32",
        {"left": "enorm", "right": "hnorm"},
        2 * width,
        {
            "left_elements": elements,
            "right_elements": elements,
            "output_elements": 2 * elements,
            "rows": rows,
            "left_width": width,
            "right_width": width,
            "width": 2 * width,
        },
        R=rows,
        L=width,
        C=width,
        J=2 * width,
    )
    g.weights["nextn.eh_proj"] = ([width, 2 * width], "Q8_0")
    g.op(
        "projected",
        "linear_rows_q8_0_checked",
        "linear_rows_q8_0_checked_f32",
        {"input": "joined"},
        width,
        {
            "rows": rows,
            "width": 2 * width,
            "channels": width,
            "input_elements": 2 * elements,
            "output_elements": elements,
            "weight_bytes": 2 * width // 32 * 34 * width,
        },
        refs={"weight": "nextn.eh_proj"},
        M=rows,
        K=2 * width,
        N=width,
    )
    return g.finish()


def load_ingress(source, rows):
    """Derive offsets from the open GGUF itself. Never trust a detached manifest."""
    from version.v8.scripts.convert_gguf_to_bump_v8 import (
        GGUFError,
        GGUFReader,
        qwen35_mtp_manifest,
        read_gguf_directory,
        validate_gguf_payload,
    )

    reader = GGUFReader(source)
    if reader._read_exact(4) != b"GGUF" or reader.u32() != 3:
        raise GGUFError("NextN requires GGUF v3")
    count, fields = reader.u64(), reader.u64()
    wanted = {"general.architecture", "general.alignment", "split.count"}
    for arch in ("qwen35", "qwen35moe"):
        wanted.update(
            arch + "." + key
            for key in (
                "block_count",
                "nextn_predict_layers",
                "embedding_length",
                "feed_forward_length",
                "attention.head_count",
                "attention.head_count_kv",
                "attention.key_length",
                "attention.value_length",
                "attention.layer_norm_rms_epsilon",
                "expert_count",
                "expert_used_count",
                "expert_feed_forward_length",
                "expert_shared_feed_forward_length",
            )
        )
    meta, tensors, start = read_gguf_directory(reader, fields, count, wanted)
    validate_gguf_payload(
        tensors, start, meta.get("general.alignment", 32), reader.file_size(), require_known_sizes=True
    )
    mapping = qwen35_mtp_manifest(meta, tensors, start)
    if mapping["status"] != "mapped":
        raise GGUFError("checkpoint has no NextN block")
    arch = meta["general.architecture"]
    width = meta[arch + ".embedding_length"]
    epsilon = meta.get(arch + ".attention.layer_norm_rms_epsilon")
    graph = nextn_ingress(rows, width, epsilon)
    weights = {}
    for key, (_, storage) in graph.weights.items():
        info = mapping["tensors"][key]
        if info["dtype"] != storage:
            raise GGUFError(f"{key}: expected {storage}, got {info['dtype']}")
        source.seek(info["offset"])
        raw = source.read(info["bytes"])
        if len(raw) != info["bytes"]:
            raise GGUFError(f"short read for {key}")
        weights[key] = raw
    return graph, weights, mapping, epsilon


def nextn_block(text, capacity):
    """Dense, single-layer text NextN. The tied table serves lookup and logits."""
    from version.v8.scripts.checked_circuit_authoring_v8 import linear

    w, inner, vocab = text["hidden_size"], text["intermediate_size"], text["vocab_size"]
    h, kv, d = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    eps = text["rms_norm_eps"]
    rope = text["rope_parameters"]
    base, fraction = rope["rope_theta"], rope["partial_rotary_factor"]
    if (any(type(x) is not int or x <= 0 for x in (w, inner, vocab, h, kv, d, capacity))
            or h % kv or capacity > text["max_position_embeddings"]
            or not 0 < eps < 1 or not math.isfinite(base) or base <= 1
            or not 0 < fraction <= 1 or (d * fraction) % 2
            or rope["rope_type"] != "default" or text["hidden_act"] != "silu"
            or text["model_type"] != "qwen3_5_text"
            or type(text["mtp_num_hidden_layers"]) is not int or text["mtp_num_hidden_layers"] != 1
            or text["attention_bias"] is not False or text["attn_output_gate"] is not True
            or text["tie_word_embeddings"] is not True or text["mtp_use_dedicated_embeddings"] is not False):
        raise ValueError("unsupported dense NextN geometry or configuration")
    rd = int(d * fraction)
    g = Graph("qwen35_nextn", 1, w, h, inner)
    del g.buffers["input"]
    g.buffers.update(token={"shape": [1]}, hidden={"shape": [1, w]})
    g.circuit["native_entry"]["params"].append({"c_type": "size_t", "name": "position"})

    def norm(name, source, width, key, rows=1):
        g.op(name, "rmsnorm_rows_checked", "rmsnorm_rows_checked_f32", {"input": source}, width,
             dict(input_elements=rows * width, input_stride=width, gamma_elements=width,
                  output_elements=rows * width, output_stride=width, rows=rows, width=width),
             refs={"gamma": g.weight(key + ".weight", width)}, R=rows, C=width, eps=eps)
        g.buffers[name]["shape"] = [rows, width]

    def project(name, source, k, n, key):
        g.weight(key + ".weight", n, k)
        g.buffers[name] = {"shape": [1, n]}
        node = linear(name, source, name, k, n, 1, key)
        node.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
        del node["weight_refs"]["bias"], node["params"]["call_constants"]["linear_bias_elements"]
        g.ops.append(node)

    block = g.circuit["block_types"]["block"]
    g.ops = block["header"]
    g.op("embedding", "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
         {"ids": "external:token"}, w,
         dict(id_elements=1, table_elements=vocab*w, vocabulary=vocab, channels=w,
              table_stride=w, output_elements=w, tokens=1, output_stride=w),
         refs={"table": g.weight("tied.weight", vocab, w)}, T=1, V=vocab, C=w)
    norm("enorm", "embedding", w, "mtp.pre_fc_norm_embedding")
    norm("hnorm", "external:hidden", w, "mtp.pre_fc_norm_hidden")
    g.op("joined", "concat_feature_rows_checked", "concat_feature_rows_checked_f32",
         {"left": "enorm", "right": "hnorm"}, 2*w,
         dict(left_elements=w, right_elements=w, output_elements=2*w, rows=1,
              left_width=w, right_width=w, width=2*w), R=1, L=w, C=w, J=2*w)
    project("projected", "joined", 2*w, w, "mtp.fc")

    g.ops = block["body"]["ops"]
    layer = "mtp.layers.0."
    attn = layer + "self_attn."
    norm("attn_norm", "projected", w, layer + "input_layernorm")
    for role, count in (("q", h), ("k", kv), ("v", kv), ("gate", h)):
        project(role, "attn_norm", w, count*d, attn + role + "_proj")
        if role in ("q", "k"):
            norm(role+"_norm", role, d, attn + role + "_norm", count)
            g.op(role+"_rope", "rope_split_partial_position_checked", "rope_split_partial_position_f32_checked",
                 {"input": role+"_norm"}, count*d,
                 dict(input_elements=count*d, output_elements=count*d, heads=count,
                      head_dim=d, rotary_dim=rd, capacity=capacity),
                 H=count, D=d, RD=rd, S=capacity, freq_base=float(base))
            g.buffers[role+"_rope"]["shape"] = [count, d]

    cache = {"cache_k": "external:cache_k", "cache_v": "external:cache_v"}
    for name in cache:
        g.buffers[name] = dict(shape=[kv, capacity, d], lifetime="sequence", mutable=True)
    g.buffers.update(scores={"shape": [h, capacity]}, staged={"shape": [h, d]})
    g.op("attention", "attention_decode_append_checked", "attention_decode_append_entry_position_checked_f32",
         dict(q="q_rope", k_new="k_rope", v_new="v", **cache), h*d,
         dict(heads=h, kv_heads=kv, head_dim=d, cache_capacity=capacity,
              q_elements=h*d, k_new_elements=kv*d, v_new_elements=kv*d,
              k_cache_elements=kv*capacity*d, v_cache_elements=kv*capacity*d,
              score_elements=h*capacity, staged_output_elements=h*d, output_elements=h*d),
         H=h, KV=kv, S=capacity, D=d)
    g.ops[-1]["graph_slots"]["outputs"] = dict(work_scores="scores", staged="staged", out="attention", **cache)
    g.op("gated", "sigmoid_gate_rows_checked", "sigmoid_gate_rows_checked_f32",
         {"input": "attention", "gate": "gate"}, h*d,
         dict(input_elements=h*d, gate_elements=h*d, output_elements=h*d, elements=h*d), N=h*d)
    project("attn_out", "gated", h*d, w, attn+"o_proj")
    g.add("attn_residual", "projected", "attn_out", w)
    norm("ffn_norm", "attn_residual", w, layer+"post_attention_layernorm")
    for key in ("gate", "up"):
        project("ffn_"+key, "ffn_norm", w, inner, layer+"mlp."+key+"_proj")
    g.op("activated", "silu_mul_rows_checked", "silu_mul_rows_checked_f32",
         {"gate": "ffn_gate", "up": "ffn_up"}, inner,
         dict(gate_elements=inner, up_elements=inner, output_elements=inner, elements=inner), N=inner)
    project("down", "activated", inner, w, layer+"mlp.down_proj")
    g.add("ffn_residual", "attn_residual", "down", w)

    g.ops = block["footer"]
    norm("draft_hidden", "ffn_residual", w, "mtp.norm")
    project("draft_logits", "draft_hidden", w, vocab, "tied")
    g.op("proposal", "argmax_last_row_checked", "audio_argmax_last_row_checked_f32",
         {"values": "draft_logits"}, 1,
         dict(values_elements=vocab, rows=1, channels=vocab, row_stride=vocab, selected_elements=1),
         R=1, C=vocab)
    g.ops[-1]["graph_slots"]["outputs"] = {"index": "proposal"}
    g.buffers["proposal"]["shape"] = [1]
    g.ops = block["body"]["ops"]
    g.circuit["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1",
        "entries": {"draft": g.circuit["native_entry"]["function"]},
        "ports": {role: execution_port(g.circuit, name) for role, name in (
            ("anchor", "token"), ("predecessor", "hidden"), ("feedback", "draft_hidden"),
            ("candidate", "proposal"), ("logits", "draft_logits"),
        )},
    }
    config = dict(num_layers=1, embed_dim=w, intermediate_size=inner, num_heads=h, num_kv_heads=kv,
                  head_dim=d, context_length=capacity, max_seq_len=capacity, vocab_size=vocab,
                  activation_buffer_dtypes={k: "i32" if k in ("token", "proposal") else "fp32" for k in g.buffers})
    return g.finish(), config


def prepare_nextn_weights(text, graph, tensors, table):
    """Lift BF16 once. Split query/gate per head and convert zero-centered RMS scales."""
    import numpy as np

    q = "mtp.layers.0.self_attn.q_proj.weight"
    gate = "mtp.layers.0.self_attn.gate_proj.weight"
    if set(tensors) != set(graph.weights) - {"tied.weight", gate}:
        raise ValueError("incomplete or unexpected draft tensors")
    arrays = {**tensors, "tied.weight": table}
    weights = {}
    for key, raw in arrays.items():
        shape = graph.weights[key][0].copy()
        if key == q:
            shape[0] *= 2
        if raw.dtype != np.uint16 or list(raw.shape) != shape:
            raise ValueError(f"expected BF16 {key} with shape {shape}")
        x = np.left_shift(raw, 16, dtype=np.uint32).view(np.float32)
        if key == q:
            heads = x.reshape(text["num_attention_heads"], 2, text["head_dim"], -1)
            x = heads[:, 0].reshape(-1, text["hidden_size"])
            weights[gate] = heads[:, 1].reshape(-1, text["hidden_size"])
        elif x.ndim == 1:
            x += 1
        weights[key] = x
    return weights


class NextNSession:
    """Serialized greedy draft KV. Position counts consumed (predecessor hidden, token) pairs.

    The caller owns target state and consumption policy. The last emitted token
    becomes the next anchor. Only authoritative hidden rows may enter retained KV.
    """

    def __init__(self, directory, text, tensors, table, capacity, steps):
        from version.v8.scripts.build_markov_mtp_v8 import compile_prefix
        from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

        if type(steps) is not int or not 1 <= steps <= capacity:
            raise ValueError("invalid speculation bound")
        graph, config = nextn_block(text, capacity)
        weights = prepare_nextn_weights(text, graph, tensors, table)
        self.width, self.vocab = text["hidden_size"], text["vocab_size"]
        self.capacity, self.steps = capacity, steps
        self.position = 0
        self._drafts = self._verified = None
        block = directory / "block"
        block.mkdir(parents=True)
        self._run, self._arena, self.view, self._lib = compile_checked_weight_graph(
            block, graph.circuit, weights, graph.weights, source_config=config)
        self._verify = compile_prefix(directory / "verify", self.vocab, steps)

    def _step(self, pos, token, hidden):
        import numpy as np

        if (type(token) is not int or not 0 <= token < self.vocab or not 0 <= pos < self.capacity
                or hidden.shape != (self.width,) or hidden.dtype != np.float32):
            raise ValueError("invalid NextN input or position")
        self.view("token", "int32")[0] = token
        self.view("hidden")[0] = hidden
        if self._run(self._arena, len(self._arena), pos):
            raise ValueError("invalid NextN computation")
        return int(self.view("proposal", "int32")[0])

    def advance(self, token, hidden):
        """Append one authoritative pair, including during sequential prefill."""
        if self._drafts is not None:
            raise ValueError("pending transaction")
        proposal = self._step(self.position, token, hidden)
        self.position += 1
        return proposal

    def propose(self, anchor, hidden, count):
        if self._drafts is not None or type(count) is not int or not 1 <= count <= self.steps:
            raise ValueError("pending transaction or invalid draft count")
        if self.position + count > self.capacity:
            raise ValueError("draft exceeds capacity")
        drafts = []
        for i in range(count):
            anchor = self._step(self.position + i, anchor, hidden)
            drafts.append(anchor)
            hidden = self.view("draft_hidden")[0]
        self._drafts = tuple(drafts)
        return self._drafts

    def verify(self, target):
        if self._drafts is None or self._verified is not None:
            raise ValueError("expected unverified proposals")
        self._verified = self._verify(target, self._drafts)
        return self._verified

    def commit(self, consumed, predecessor_rows):
        """Rebuild accepted draft inputs with target states, discarding the speculative tail.

        Row zero is the target state after the anchor. The anchor pair itself
        already used a target state. Unconsumed positions are overwritten on reuse.
        """
        import numpy as np

        if (self._verified is None or type(consumed) is not int or not 1 <= consumed <= len(self._verified)
                or self.position + consumed > self.capacity or predecessor_rows.dtype != np.float32
                or predecessor_rows.shape != (consumed - 1, self.width)):
            raise ValueError("invalid consumption boundary or target states")
        for i, row in enumerate(predecessor_rows):
            self._step(self.position + i + 1, self._verified[i], row)
        self.position += consumed
        self.cancel()

    def cancel(self):
        self._drafts = self._verified = None
