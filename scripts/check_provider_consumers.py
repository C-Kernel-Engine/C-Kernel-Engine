"""Replay registered small generated consumers of changed provider maps or C sources."""

import argparse
from functools import lru_cache
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version.v8.scripts.build_cosmos_camera_policy_step_v8 import build_circuit as cosmos
from version.v8.scripts.build_intellect3_router_v8 import build_circuit as intellect3
from version.v8.scripts.build_lingbot_action_router_v8 import build_circuit as lingbot_router
from version.v8.scripts.build_lingbot_velocity_v8 import build_circuit as lingbot_velocity
from version.v8.scripts.build_reki_action_stack_v8 import build_circuit as reki
from version.v8.scripts.build_smolvla_action_ingress_v8 import build_circuit as smol
from version.v8.scripts.unlimited_ocr_bridge_v8 import unlimited_ocr_bridge_circuit


def consumer_graphs():
    yield "cosmos_camera_policy_step.py::test_camera_conditions_the_native_joint_policy_step", cosmos(
        2, 5, 3, height=16, width=16, model_width=18, base_channels=7, latent_channels=3,
        heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=3, axis_pairs=(1, 1), action_width=7, banks=3)[0]
    yield "unlimited_ocr_bridge.py::test_generated_bridge_rejects_old_features_and_frames_rows", unlimited_ocr_bridge_circuit(2, 3, 2, 2, 2)
    yield "lingbot_action_router.py::test_generated_lingbot_action_router[False]", lingbot_router(9)[0]
    yield "lingbot_action_layer.py::test_generated_lingbot_velocity", lingbot_velocity(3, 3, layers=2)[0]
    yield "intellect3_router.py::test_generated_intellect3_router[synthetic]", intellect3(3)[0]
    yield "reki_action_stack.py::test_generated_expert_stack[1-0]", reki(
        5, 3, 0, 7, width=16, source_width=13, heads=2, inner=23, rotary_dim=4, layers=1)[0]
    yield "smolvla_action_ingress.py::test_generated_smolvla_action_ingress", smol(5, 7, 12)[0]


@lru_cache(maxsize=None)
def provider_files(provider):
    path = Path("version/v8/kernel_maps") / (provider + ".json")
    sources = json.loads((ROOT / path).read_text())["impl"]["sources"]
    return {str(path), *sources}


def selected(paths):
    hits = {}
    for test, graph in consumer_graphs():
        for op in graph["block_types"]["block"]["body"]["ops"]:
            provider = op["kernel"]
            if paths.intersection(provider_files(provider)):
                hits.setdefault("tests/test_v8_" + test, set()).add(provider)
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--changed-since", metavar="BASE",
                        help="select changed files from the proposed merge relative to its base parent")
    parser.add_argument("--staged", action="store_true", help="read the disposable local merge index")
    args = parser.parse_args()
    if args.staged and not args.changed_since:
        parser.error("--staged requires --changed-since BASE")
    if not args.paths and not args.changed_since:
        parser.error("provide a source or map path, or --changed-since BASE")
    paths = {str(p.resolve(strict=True).relative_to(ROOT)) for p in args.paths}
    if args.changed_since:
        base = subprocess.check_output(["git", "rev-parse", "--verify", args.changed_since + "^{commit}"],
                                       cwd=ROOT, text=True).strip()
        target = ["--cached", base] if args.staged else [base, "HEAD"]
        changed = subprocess.check_output(["git", "diff", "--name-only", "-z", *target, "--"], cwd=ROOT)
        paths.update(p.decode() for p in changed.split(b"\0") if p)
    hits = selected(paths)
    if not hits and args.changed_since:
        print("No matching source or map in the registered consumer graphs.")
        return 0
    if not hits:
        parser.exit(2, "No registered consumer for this change. Run the map's unit tests.\n")
    for test, providers in hits.items():
        print(test, ", ".join(sorted(providers)), flush=True)
    if args.list:
        return 0
    # The three robotics reference suites skip without their CPU oracle.
    if any(
        "lingbot_action_router" in t
        or "lingbot_action_layer" in t
        or "reki_action_stack" in t
        or "smolvla_action_ingress" in t
        for t in hits
    ):
        import torch  # noqa: F401
    return subprocess.call([sys.executable, "-m", "pytest", "-q", *hits], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
