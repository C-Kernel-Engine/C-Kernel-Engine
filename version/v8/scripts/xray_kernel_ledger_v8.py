"""Inspect live kernel reductions and historical oracle comparisons in the planner ledger."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V8 = ROOT / "version/v8"
sys.path.insert(0, str(ROOT))
from version.v8.scripts import performance_ledger_v8 as ledger
from version.v8.scripts.xray_numerical_parity_v8 import _metrics


def load(path):
    return json.loads(path.read_text())


def inventory():
    """Include alternate schedules and logical-only sites even without observations."""
    execution = load(V8 / "contracts/numerical_execution.json")["contracts"]
    attention = load(V8 / "contracts/attention_reductions.json")["contracts"]
    oracles = load(V8 / "testing/kernel_oracles.json")
    sites = {name: site for name, _, _, site in
             (line.split("\t") for line in (V8 / "contracts/logical_reductions.tsv").read_text().splitlines())}
    for path in sorted((V8 / "kernel_maps").glob("*.json")):
        doc = load(path)
        if "id" not in doc or "op" not in doc:
            continue
        name = doc["id"]
        caps = doc.get("numerical_capabilities", [])
        schedules = {key: dict(binding=cap, contract=attention[key])
                     for key, cap in doc.get("supported_reductions", {}).items()}
        yield dict(provider=name, operation=doc["op"], map=path.name,
                   map_sha256=ledger.digest(ledger.canonical(doc)),
                   registered_oracle=oracles.get(name, {}).get("oracle"),
                   logical_sites=sites.get(name), attention=schedules,
                   storage_capabilities=caps if isinstance(caps, dict) else None,
                   numerical=[dict(binding=cap, contract=execution[cap["contract_id"]])
                              for cap in caps if isinstance(cap, dict)])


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


def history(path, provider=None):
    if not path.exists():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='kernel_oracles_v1'").fetchone():
            return
        sql = "SELECT id,provider,payload FROM kernel_oracles_v1"
        for key, name, payload in db.execute(sql + (" WHERE provider=?" if provider else ""),
                                             (provider,) if provider else ()):
            item = json.loads(payload)
            if ledger.digest(payload.encode()) != key or item["provider"] != name:
                raise ValueError("corrupt kernel oracle history")
            yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider")
    parser.add_argument("--ledger", type=Path, action="append", help="read one or more planner databases")
    args = parser.parse_args()
    rows = [r for r in inventory() if not args.provider or r["provider"] == args.provider]
    if not rows:
        parser.error("unknown provider")
    comparisons = [item for path in args.ledger or [ledger.database()]
                   for item in history(path, args.provider)]
    print(json.dumps(dict(capabilities=rows, historical_comparisons=comparisons), indent=2))


if __name__ == "__main__":
    main()
