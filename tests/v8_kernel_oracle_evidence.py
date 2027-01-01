"""Record registered native comparisons with the test-only NumPy and PyTorch oracles."""
from contextlib import closing
from datetime import datetime, timezone
import sqlite3
import subprocess

import numpy as np

from version.v8.scripts.xray_kernel_ledger_v8 import ROOT, V8, inventory, ledger, load
from version.v8.scripts.xray_numerical_parity_v8 import _metrics


def compare_serial(folder, library, reference, actual, *, operands, atol, output, path=None):
    """Record one registered oracle comparison for a single fixed, serial checked call."""
    from version.v8.scripts.checked_bundle_evidence_v8 import digest_json, verify_loaded_identity

    identity = load(folder / "build-identity.json")
    inputs = identity["identity_inputs"]
    build = digest_json(inputs)
    if build != identity["build_identity_sha256"] or ledger.digest(
            (folder / "call.json").read_bytes()) != inputs["call_ir_sha256"]:
        raise ValueError("stale build or call IR")
    verify_loaded_identity(library, build)
    plan = load(folder / "call.json")
    op, = plan["operations"]
    name = op["call_abi"]["kernel_id"]
    row = next(r for r in inventory() if r["provider"] == name)
    doc = load(V8 / "kernel_maps" / row["map"])
    if inputs["selected_provider_sha256"] != {name: digest_json(dict(doc, _source_file=row["map"]))}:
        raise ValueError("stale kernel map")
    item, = row["numerical"]
    cap, contract = item["binding"], item["contract"]
    policy = inputs["build_policy"]
    backend, version = "numpy", np.__version__
    if not isinstance(reference, np.ndarray):
        import torch
        if not isinstance(reference, torch.Tensor) or reference.device.type != "cpu":
            raise ValueError("unsupported oracle")
        backend, version = "pytorch", torch.__version__
        reference = reference.detach().numpy()
    if (cap["implementation"]["threading"]["runtime"] != "serial" or policy["openmp"]
            or cap["function"] != op["function"] or plan["mode"] not in cap["phases"]
            or row["registered_oracle"] != backend or not cap["explicit_selector"]
            or policy["fp_contract"] != "off"):
        raise ValueError("expected fixed serial replay with registered oracle")
    if output not in {arg["name"] for arg in op["args"] if arg["source"].startswith("output:")}:
        raise ValueError("unknown output")
    if (not np.isfinite(atol) or atol < 0 or not reference.size or not operands
            or reference.dtype != actual.dtype or reference.dtype != np.float32):
        raise ValueError("invalid comparison")
    metrics = _metrics(reference, actual, [str(i) for i in range(reference.ndim)])
    passed = metrics["finite"] and metrics["max_abs"] <= atol
    host = ledger.target()
    row = dict(provider=name, output=output, map_sha256=row["map_sha256"], contract=cap["contract_id"],
               semantics_sha256=digest_json(contract), reduction=contract["reduction"],
               arithmetic=cap["arithmetic"], phase=plan["mode"], build=build,
               revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               clean_tracked_files=not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
               cpu=host["cpu"]["model name"], affinity=host["affinity"], compiler=inputs["compiler"],
               target_isa=policy["target_isa"], target_flags=inputs["target_flags"],
               threads=1, thread_source="serial provider", backend="checked C",
               oracle=backend, oracle_version=version, shape=list(reference.shape),
               operands=[dict(shape=list(x.shape), dtype=str(x.dtype), sha256=ledger.digest(x.tobytes()))
                         for x in operands], reference_sha256=ledger.digest(reference.tobytes()),
               actual_sha256=ledger.digest(actual.tobytes()), atol=atol, passed=bool(passed),
               measured_utc=datetime.now(timezone.utc).isoformat(),
               metrics={k: None if isinstance(v, float) and not np.isfinite(v) else v
                        for k, v in metrics.items()})
    payload = ledger.canonical(row)
    path = path or ledger.database()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS kernel_oracles_v1
                      (id TEXT PRIMARY KEY, provider TEXT NOT NULL, payload TEXT NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS kernel_provider_v1 ON kernel_oracles_v1(provider)")
        db.execute("INSERT INTO kernel_oracles_v1 VALUES (?,?,?)",
                   (ledger.digest(payload), name, payload.decode()))
    if not passed:
        raise ValueError(f"{name} failed oracle comparison: {metrics}")
    return row
