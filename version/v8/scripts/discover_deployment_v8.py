"""List deployment coverage by source and run selected trusted package checks."""
import argparse
import json
from pathlib import Path
import re

from certify_independent_deployment_v8 import check_deployment
from report_model_host_ownership_v8 import ROOT, inventory


def model_directory():
    """Keep grouped reader-facing rows grouped, without inferring member support."""
    text = (ROOT/"README.md").read_text().split("### Run More Models Now", 1)[1].split("## Discovery", 1)[0]
    column = None
    for line in text.splitlines():
        if not line.startswith("|"):
            column = None
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if column is None:
            column = cells.index("Family") if "Family" in cells else 0
        elif not cells[0].startswith("---"):
            yield cells[column].strip("*")


def targets():
    entries = {}

    def add(kind, name):
        key = kind + "-" + re.sub("[^a-z0-9]+", "-", name.lower()).strip("-")
        if key in entries and entries[key]["name"] != name:
            raise ValueError(f"ambiguous deployment ID {key}")
        entries[key] = dict(source=kind, name=name)

    for name in model_directory():
        add("guide", name)
    for family, row in inventory()["families"].items():
        add("family", family)
        for name in row["regressions"]:
            add("regression", name)
        for name in row["circuits"]:
            add("circuit", name)
    v8 = ROOT/"version/v8"
    for path in sorted((v8/"model_maps").glob("*.json")):
        for arch in json.loads(path.read_text()).get("architectures", {}):
            add("architecture", arch)
    for source in json.loads((v8/"regression/mtp_sources.json").read_text()):
        add("mtp", source["repo"])
    vision = json.loads((v8/"regression/vision_sources.json").read_text())
    for row in vision["releases"]:
        add("vision", row[vision["fields"].index("repo")])
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="exact deployment ID, repeatable")
    parser.add_argument("--verify", type=Path, nargs=2, metavar=("PACKAGES", "REFERENCES"),
                        help="execute the selected trusted packages, missing inputs fail")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    entries = targets()
    selected = sorted(set(args.model or entries))
    if not selected or set(selected) - entries.keys():
        parser.error("no targets or unknown deployment ID")
    results = {}
    for key in selected:
        result = check_deployment(key, args.verify)
        results[key] = {**entries[key], **result}
        if not args.json:
            print(f"{result['status']:11} {key}  {entries[key]['name']}  {result.get('error', '')}".rstrip())
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("Entries overlap. Only the tested package and fixture are certified.")
        print("Use --model ID --verify PACKAGES REFERENCES to require isolated execution.")
    return int(any(row["status"] == "fail" for row in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
