"""Require actual passes for the v8 gradient regression inventory."""

import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree

INVENTORY = Path(__file__).with_name("gradient_gate_v8.json")


def check(report, inventory=INVENTORY):
    required = json.loads(inventory.read_text())
    if not required or "" in required:
        raise ValueError("empty gradient inventory entry or file")
    seen = set()
    for case in ElementTree.parse(report).iter("testcase"):
        key = f"{case.attrib['classname']}::{case.attrib['name']}"
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
            raise ValueError(f"gradient check did not pass: {key}")
        if key in seen:
            raise ValueError(f"duplicate gradient check: {key}")
        probes = set()
        for prop in case.findall("properties/property"):
            name = prop.attrib["name"]
            if not name.startswith("gradient."):
                continue
            tensor = name.removeprefix("gradient.")
            metrics = json.loads(prop.attrib["value"])
            analytic, numerical = metrics["analytic"], metrics["numerical"]
            error = abs(analytic - numerical)
            tolerance = 2e-4 + 5e-4 * analytic
            if (tensor in probes or not math.isfinite(error) or analytic <= 0
                    or error > tolerance or metrics["absolute_error"] != error
                    or metrics["tolerance"] != tolerance):
                raise ValueError(f"invalid directional gradient: {key} {tensor}")
            probes.add(tensor)
        missing = set(required.get(key, [])) - probes
        if missing:
            raise ValueError(f"missing gradient probes: {key} {sorted(missing)}")
        seen.add(key)
    if required.keys() - seen:
        raise ValueError(f"missing gradient checks: {sorted(required.keys() - seen)}")
    return len(seen)


if __name__ == "__main__":
    print(f"Verified {check(sys.argv[1])} gradient checks")
