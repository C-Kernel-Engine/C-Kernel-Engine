"""Separate unchanged CKE output contracts from optional FP32 drift budgets."""
import argparse
import json
import math
from pathlib import Path


def index(rows, keys):
    result = {}
    for row in rows:
        identity = tuple(row[key] for key in keys)
        if identity in result:
            raise ValueError(f"duplicate evidence {identity}")
        result[identity] = row
    if not result:
        raise ValueError("empty evidence")
    return result


def metric_changes(old, new, fields, where):
    changes = []
    for name in fields:
        a, b = old[name], new[name]
        for value in (a, b):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {name} at {where}")
        if (b < a if name == "overlap" else b > a):
            changes.append(dict(where, metric=name, before=a, after=b))
    return changes


def unchanged_outputs(before, after):
    """For unrelated variants compare CKE bits only. No cross-dtype metric."""
    for key in ("schema", "weights_manifest.json_sha256", "ck_threads"):
        if before[key] != after[key]:
            raise ValueError(f"changed CKE contract: {key}")
    if before.get("error") or after.get("error"):
        raise ValueError("incomplete capture")
    keys = ("length", "token_sha256", "prefill_policy")
    old, new = (index(r["cases"], keys) for r in (before, after))
    if old.keys() != new.keys():
        raise ValueError("changed prompt coverage or replay policy")
    changes = []
    for identity, row in old.items():
        a, b = row["ck_logits_sha256"], new[identity]["ck_logits_sha256"]
        if not a or not b:
            raise ValueError("missing CKE logits hash")
        if a != b:
            changes.append(dict(zip(keys, identity), metric="ck_logits_sha256", before=a, after=b))
    return changes


def fp32_drift_increases(before, after):
    """Compare only matched FP32 references, even when the absolute gate is red."""
    for report in (before, after):
        if report.get("error") or report["scope"] != "full_logits" or report["runtime"] != "pytorch":
            raise ValueError("need complete PyTorch full-logit reports")
    for key in ("schema", "runtime_evidence", "weights_manifest.json_sha256", "reference_projection",
                "ck_threads", "max_abs", "max_logprob_delta"):
        if before[key] != after[key]:
            raise ValueError(f"changed comparison contract: {key}")
    if before.get("layer_max_abs") != after.get("layer_max_abs"):
        raise ValueError("changed boundary budget")
    keys = ("length", "token_sha256", "prefill_policy")
    old, new = (index(r["cases"], keys) for r in (before, after))
    if old.keys() != new.keys():
        raise ValueError("changed prompt coverage or replay policy")
    changes = []
    for identity, a in old.items():
        b = new[identity]
        where = dict(zip(keys, identity))
        if (a["reference_logits_sha256"] != b["reference_logits_sha256"] or
                a["reference_token"] != b["reference_token"]):
            raise ValueError(f"changed reference at {identity}")
        if a["ck_token"] == a["reference_token"] and b["ck_token"] != b["reference_token"]:
            changes.append(dict(where, metric="winner", before=a["ck_token"], after=b["ck_token"]))
        changes.extend(metric_changes(a, b, ("max_abs", "rmse", "logprob_delta", "overlap"), where))
        if before.get("layer_max_abs") is None:
            continue
        fields = ("layer", "checkpoint", "module", "width")
        left, right = (index(c["decoder_drift"]["boundaries"], fields) for c in (a, b))
        if list(left) != list(right):
            raise ValueError(f"changed boundary sequence at {identity}")
        for stage, row in left.items():
            changes.extend(metric_changes(row, right[stage], ("max_abs", "rmse"),
                                          dict(where, **dict(zip(fields, stage)))))
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--contract", choices=["unchanged", "fp32-drift"], required=True)
    args = parser.parse_args()
    old, new = (json.loads(p.read_text()) for p in (args.baseline, args.candidate))
    try:
        unchanged = args.contract == "unchanged"
        changes = unchanged_outputs(old, new) if unchanged else fp32_drift_increases(old, new)
    except (KeyError, ValueError, TypeError) as exc:
        parser.error(f"incomparable evidence: {exc}")
    passed = not changes and (unchanged or new["status"] == "pass")
    print(json.dumps(dict(contract=args.contract, passed=passed, candidate_status=new["status"], changes=changes), indent=2))
    raise SystemExit(int(not passed))
