"""Attach the source inventory and same-run oracle evidence to the dated nightly report."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess


def summarize(index, bindings, audit, identity, commit):
    if (not identity or identity.get("repository_commit") != commit
            or audit["registry_commit"] != commit or audit["run"] != identity):
        raise ValueError("kernel audit and nightly report must describe this checkout and run")
    evidence = {row["id"]: row["evidence"] for row in audit["kernels"]}
    providers = {row["provider"] for row in bindings if row["provider"]}
    if not providers or providers != evidence.keys() or len(evidence) != len(audit["kernels"]):
        raise ValueError("compiled provider set differs from the nightly oracle inventory")
    compiled = defaultdict(set)
    for row in bindings:
        if row["source"].startswith("src/kernels/"):
            compiled[row["source"], row["symbol"]].add(row["provider"])
    families = defaultdict(list)
    for row in index:
        source, symbol = row["source"], row["symbol"]
        maps = row["direct_maps"]
        if compiled.pop((source, symbol), None) != set(maps or [None]):
            raise ValueError(f"missing or inconsistent compiled binding for {source} {symbol}")
        entry = dict(symbol=symbol, maps={name: evidence[name] for name in maps})
        if not maps:
            entry.update(role=row["unbound_abi"]["role"], target=row["unbound_abi"]["target"],
                         chain=row["caller_chain"], roots=row["root_maps"])
        families[source].append(entry)
    if compiled or not families:
        raise ValueError("source inventory does not account for all compiled public symbols")
    files = []
    totals = Counter()
    for source, entries in families.items():
        direct = sum(bool(item["maps"]) for item in entries)
        counts = dict(total=len(entries), direct=direct, remaining=len(entries) - direct,
                      indirect=sum(bool(item.get("chain")) for item in entries),
                      passed=sum("pass" in item["maps"].values() for item in entries))
        totals.update(counts)
        files.append(dict(source=source, **counts, entries=sorted(
            entries, key=lambda item: (bool(item["maps"]), item["symbol"]))))
    files.sort(key=lambda item: (-item["remaining"], item["source"]))
    return dict(commit=commit, providers=len(providers), **totals, files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, default=Path("build/coverage"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    folder = args.coverage / "standards"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    data = summarize(json.loads((folder / "kernel-symbols.json").read_text()),
                     json.loads((folder / "native-bindings.json").read_text()),
                     json.loads((args.coverage / "audit.json").read_text()),
                     report.get("run_identity"), commit)
    report["kernel_source_coverage"] = data
    tmp = args.report.with_suffix(".tmp")
    tmp.write_text(json.dumps(report) + "\n")
    tmp.replace(args.report)
    print(f"## Kernel coverage at {commit[:12]}\n")
    print(f"{data['total']} compiled definitions, {data['providers']} maps, "
          f"{data['remaining']} without direct maps.\n")
    print("| Source | Public | Direct | Passing oracle | Indirect only | Remaining |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in data["files"]:
        print("| {source} | {total} | {direct} | {passed} | {indirect} | {remaining} |".format(**row))


if __name__ == "__main__":
    main()
