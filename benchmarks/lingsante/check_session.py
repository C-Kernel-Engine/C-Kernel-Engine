"""Compare native decisions, routes and every logit against an external run."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from check_replay import logits, records


def compare(log, out, oracle_log, reference, prompt, fmt, policy):
    trace = records(log)
    expected = records(oracle_log)
    layers = [r for r in expected if "layer" in r]
    if reference.is_dir():
        steps = len(layers) // 72
        if (
            not steps
            or [r["layer"] for r in layers] != list(range(72)) * steps
            or [r["step"] for r in layers] != [i // 72 for i in range(steps * 72)]
        ):
            raise ValueError("invalid streaming reference")
        gold = np.stack([logits(reference / f"{t}.f32") for t in range(steps)])
        if len(prompt) > steps:
            raise ValueError("wrong prompt length")
    else:
        steps = len(prompt)
        if [r["layer"] for r in layers] != list(range(72)):
            raise ValueError("invalid oracle coverage")
        if reference.stat().st_size != steps * 157184 * 4:
            raise ValueError("wrong reference length")
        gold = np.fromfile(reference, dtype="<f4").reshape(steps, -1)
    if not np.isfinite(gold).all():
        raise ValueError("nonfinite reference")
    if len(trace) != steps * 73 + 1:
        raise ValueError("wrong native trace length")
    summary = trace[-1]
    if (
        summary["format"] != fmt
        or summary["mlp_policy"] != policy
        or summary["prompt"] != prompt
    ):
        raise ValueError("wrong candidate settings")
    metrics = []
    tokens = list(prompt)
    for t in range(steps):
        token = tokens[t]
        for i in range(72):
            row = trace[73 * t + i]
            if reference.is_dir():
                ids = layers[t * 72 + i]["ids"]
            else:
                ids = layers[i]["ids"][t] if i >= 4 else []
            if len(ids) != (8 if i >= 4 else 0) or (
                row["step"],
                row["layer"],
                row["ids"],
            ) != (t, i, ids):
                raise ValueError(f"route mismatch at step {t}, layer {i}")
        scores = logits(out / f"{t}.f32")
        diff = scores - gold[t]
        peak = float(np.max(np.abs(diff)))
        relative = float(
            np.linalg.norm(diff) / max(1e-12, np.linalg.norm(gold[t].astype(float)))
        )
        record = trace[73 * t + 72]
        if (
            record["step"] != t
            or record["token"] != token
            or record["next_id"] != gold[t].argmax()
            or scores.argmax() != gold[t].argmax()
            or peak > 1e-4
            or relative > 1e-5
        ):
            raise ValueError((t, record, peak, relative))
        if t >= len(prompt) - 1:
            tokens.append(record["next_id"])
        metrics.append(dict(**record, max_abs=peak, relative_l2=relative))
    if summary["tokens"] != tokens:
        raise ValueError("inconsistent output tokens")
    return dict(
        format=fmt, mlp_policy=policy, steps=metrics, routes_matched=steps * 544
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["log", "out", "oracle_log", "reference"]:
        p.add_argument(name, type=Path)
    p.add_argument("--prompt", nargs="+", type=int, required=True)
    p.add_argument(
        "--fmt", choices=["fp8", "iq1_s", "iq2_xxs", "iq3_xxs"], required=True
    )
    p.add_argument("--policy", choices=["config", "publisher"], required=True)
    p.add_argument(
        "--ledger", type=Path, help="archive only on the machine that ran the candidate"
    )
    args = vars(p.parse_args())
    ledger = args.pop("ledger")
    result = compare(**args)
    if ledger:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from version.v8.scripts.bringup_checklist_v8 import archive_workflow

        case = dict(status="pass", **result)
        ref = args["reference"]
        digest = hashlib.sha256()
        for path in (
            [ref / f"{t}.f32" for t in range(len(result["steps"]))]
            if ref.is_dir()
            else [ref]
        ):
            digest.update(path.read_bytes())
        report = dict(
            status="partial",
            kind="mapped_decoder_replay",
            cases={str(len(result["steps"])): case},
            log_sha256=hashlib.sha256(args["log"].read_bytes()).hexdigest(),
            oracle_sha256=digest.hexdigest(),
        )
        result["ledger_id"] = archive_workflow(
            ledger, "inclusionAI/LingSante-3.1-flash", report, args["out"]
        )
    print(json.dumps(result, indent=2))
