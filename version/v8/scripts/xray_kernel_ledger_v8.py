"""Inspect live kernel reductions and historical oracle comparisons in the planner ledger."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[3]
V8 = ROOT / "version/v8"
sys.path.insert(0, str(ROOT))
from version.v8.scripts import performance_ledger_v8 as ledger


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
