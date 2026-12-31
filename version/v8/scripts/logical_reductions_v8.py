"""Logical reduction sites for providers without a dispatch contract.

Each site is a reduction operator and a logical axis. Site order does not
prescribe the order of floating point arithmetic. Only the numerical and
attention resolvers can grant execution capabilities.
"""

from pathlib import Path

INVENTORY = Path(__file__).resolve().parents[1] / "contracts/logical_reductions.tsv"

ATTENTION = "dot:head_dim max:visible_keys sum:visible_keys weighted_sum:visible_keys"
MLP = "dot:hidden_gate dot:hidden_up dot:intermediate"
MLP_GRAD = "dot:hidden dot:intermediate sum:rows"
NORM_GRAD = "dot:features sum:rows"
SITES = {
    "attention": ATTENTION,
    "attention_cross_token_major_checked": ATTENTION,
    "attention_sliding": ATTENTION,
    "mla_attention": ATTENTION,
    "attention.backward": "dot:value_dim dot:visible_keys weighted_sum:visible_keys sum:queries",
    "gated_deltanet": "dot:state_key dot:state_query",
    "gated_deltanet.backward": "dot:state_key dot:state_value sum:state_elements",
    "gated_shared_swiglu_expert_mlp": MLP + " dot:shared_gate",
    "gemm": "dot:k",
    "gemv": "dot:k",
    "kv_lora_decompress": "dot:latent",
    "layernorm": "mean:features variance:features",
    "linear_rows_checked": "dot:input_features",
    "linear_rows_checked_no_bias": "dot:input_features",
    "moe_swiglu_expert_mlp": MLP + " weighted_sum:routes",
    "moe_swiglu_expert_mlp.backward": MLP_GRAD + " sum:routes",
    "patch_projection": "dot:patch_elements",
    "ple_gate_conv_inject": "sum_squares:features dot:features dot:taps",
    "qk_norm": "sum_squares:head_dim",
    "recurrent_norm_gate": "sum_squares:head_dim",
    "recurrent_norm_gate.backward": "sum_squares:head_dim dot:head_dim sum:rows",
    "recurrent_qk_l2_norm.backward": "sum_squares:head_dim dot:head_dim",
    "rmsnorm": "sum_squares:features",
    "rmsnorm.backward": NORM_GRAD,
    "shared_swiglu_expert_mlp": MLP,
    "shared_swiglu_expert_mlp.backward": MLP_GRAD,
    "ssm_conv1d": "dot:taps",
    "ssm_conv1d.backward": "sum:overlapping_windows sum:tokens",
}


def declarations(providers, resolved, path=INVENTORY):
    """Reject stale, ambiguous and incomplete records before counting them."""
    result = {}
    for line in path.read_text().splitlines():
        name, symbol, kind, sites = line.split("\t")
        if name in result or name in resolved:
            raise ValueError(f"{name}: duplicate reduction ownership")
        provider = providers.get(name, {})
        if symbol != provider.get("impl", {}).get("function"):
            raise ValueError(f"{name}: stale reduction provider")
        expected = provider["op"]
        if "backward" in symbol:
            expected += ".backward"
        if kind != expected or SITES.get(kind) != sites:
            raise ValueError(f"{name}: invalid reduction sites for {expected}")
        result[name] = ["logical_only:" + kind + "/" + sites.replace(" ", ",")]
    return result
