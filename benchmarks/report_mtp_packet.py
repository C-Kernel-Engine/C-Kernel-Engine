"""Join --profile-ops output to the matching generated target call IR."""
import argparse
import collections
import json
from pathlib import Path


def geometry(op):
    """Return shape and logical weight bytes per row, ignoring cache/packet reuse."""
    a = {arg["name"]: int(arg["expr"]) for arg in op["args"] if arg["expr"].isdigit()}
    fn = op["function"]
    if fn.startswith("linear_rows_q8_0_checked"):
        return (a["width"], a["channels"]), a["weight_bytes"]
    if fn == "linear_rows_checked_f32":
        return (a["input_channels"], a["output_channels"]), 4*a["input_channels"]*a["output_channels"]
    if fn in ("routed_swiglu_experts_checked_f32", "routed_swiglu_experts_checked_q4_k_q8_0",
              "routed_swiglu_experts_checked_q4_k_q8_0_q8_activation"):
        bank = 2*a["matrix_bytes"] + a.get("down_matrix_bytes", a["matrix_bytes"])
        return (a["hidden_dim"], a["inner"], a["top_k"]), bank//a["slots"]*a["top_k"]
    return (), None


def report(ops, profile):
    result = {}
    for phase in ("prefix", "target"):
        times = profile[phase+"_packet_op_ns"]
        if len(times) != len(ops) or sum(times) > profile[phase+"_ns"]:
            raise ValueError("packet timings do not match call count or phase duration")
        totals = collections.Counter()
        count = collections.Counter()
        for op, ns in zip(ops, times, strict=True):
            shape, size = geometry(op)
            key = op["function"], shape, size
            totals[key] += ns
            count[key] += 1
        groups = []
        for key, ns in totals.most_common():
            fn, shape, size = key
            row = dict(function=fn, shape=shape, operations=count[key], ns=ns)
            if size is not None:
                row["weight_bytes_per_op_row"] = size
                if phase == "target" and ns:
                    row["logical_weight_GB_s"] = size*count[key]*profile["target_rows"]/ns
            groups.append(row)
        result[phase] = dict(packet_ns=sum(times), groups=groups)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("call_ir", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(json.loads(args.call_ir.read_text())["operations"],
                            json.loads(args.replay.read_text())["profile"]), indent=2))
