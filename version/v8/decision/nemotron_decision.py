"""Author the checked Ministral graph for independent decision reads."""
from version.v8.decision.build_bison_backbone import Backbone


class MinistralDecision(Backbone):
    norm_provider = "rmsnorm_rows_bf16_checked"

    def block(self, index, source, dim, kv):
        prefix = f"layer{index}_"
        base = f"model.layers.{index}."
        width, inner, rows = self.width, self.inner, self.rows
        heads = self.heads
        if heads * dim != width or heads % kv:
            raise ValueError("incompatible GQA geometry")

        def projection(name, x, weight, k, n):
            return self.project(prefix + name, x, base + weight + ".weight", k, n)

        x = self.norm(prefix + "norm", source, base + "input_layernorm.weight", rows, width, [rows, width])
        q = projection("q", x, "self_attn.q_proj", width, width)
        k = projection("k", x, "self_attn.k_proj", width, kv * dim)
        v = projection("v", x, "self_attn.v_proj", width, kv * dim)
        q = self.rotate(prefix + "qr", q, heads, dim, "full")
        k = self.rotate(prefix + "kr", k, kv, dim, "full")
        ctx = self.attend(prefix, q, k, v, dim, kv, "full", dim ** -0.5)
        attn = projection("o", ctx, "self_attn.o_proj", width, width)
        residual = self.pointwise(prefix + "residual", "add_bf16_checked", {"left": source, "right": attn}, width)
        x = self.norm(prefix + "post", residual, base + "post_attention_layernorm.weight",
                      rows, width, [rows, width])
        gate = projection("gate", x, "mlp.gate_proj", width, inner)
        up = projection("up", x, "mlp.up_proj", width, inner)
        act = self.pointwise(prefix + "act", "swiglu_bf16_checked", {"gate": gate, "up": up}, inner)
        down = projection("down", act, "mlp.down_proj", inner, width)
        return self.pointwise(prefix + "out", "add_bf16_checked", {"left": residual, "right": down}, width)


def build(config, packed, table_size, labels, *, tree64=False, blas=False):
    rows = len(packed.token_ids)
    dim = config["head_dim"]
    graph = MinistralDecision(rows, table_size, config["hidden_size"], config["num_attention_heads"],
                              config["intermediate_size"], config["rms_norm_eps"], blas=blas and not tree64,
                              projection="linear_rows_bf16_tree64_checked" if tree64 else None)
    if tree64:
        if dim % 64 or graph.inner % 64:
            raise ValueError("tree64 requires head and FFN widths divisible by 64")
        graph.attention_operation = "attention_packed_tree64"
        graph.attention_provider = "attention_ranges_checked_bf16_tree64"
    graph.graph["name"] = "ministral_decision"
    hidden = "input"
    for i in range(config["num_hidden_layers"]):
        hidden = graph.block(i, hidden, dim, config["num_key_value_heads"])
    graph.readout(hidden, len(packed.answers), labels, norm_weight="model.norm.weight")
    return graph


def options(question, config):
    kind = question.get("type")
    criteria = question.get("criteria")
    if not isinstance(question.get("instructions"), str) or not question["instructions"].strip():
        raise ValueError("nonempty instructions required")
    if set(question) - {"type", "instructions", "criteria"}:
        raise ValueError("unknown question field")
    if kind == "choice" and isinstance(criteria, dict):
        names, meanings = list(criteria), list(criteria.values())
    elif kind == "score" and isinstance(criteria, list):
        names, meanings = list(map(str, range(len(criteria)))), criteria
    elif kind == "noul" and (criteria is None or isinstance(criteria, dict)):
        criteria = {} if criteria is None else criteria
        if set(criteria) - {"true", "false"}:
            raise ValueError("unknown boolean criterion")
        names = config["noul_options"]
        meanings = [criteria.get("false", "No, the condition does not hold."),
                    criteria.get("true", "Yes, the condition holds.")]
    else:
        raise ValueError("invalid question type or criteria")
    codes = config["labels"][kind][:len(names)]
    if len(codes) != len(names) or len(names) < 2 or not all(isinstance(x, str) and x for x in names + meanings):
        raise ValueError("invalid options")
    return [dict(code=c, label=n, meaning=m) for c, n, m in zip(codes, names, meanings)]


def diagnostic_circuit():
    """The two isolated reads used by the bounded decision parity test."""
    from version.v8.decision.packed_question_layout import PackedQuestionLayout

    cfg = dict(hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
               intermediate_size=24, num_hidden_layers=2, rms_norm_eps=1e-5)
    layout = PackedQuestionLayout((0, 1, 2, 0, 3, 4, 2), (0, 1, 2, 0, 1, 2, 3),
                                  ((0, 3, 3, 3),) * 3 + ((3, 7, 7, 7),) * 4,
                                  (), (("first", 2, ()), ("second", 6, ())))
    return build(cfg, layout, 5, 3).graph
