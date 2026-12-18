"""Trace direct calls in a trusted, straight-line x86-64 checked image entry.

This is a Linux validation tool. Run with the repo Python for Clang reconciliation.
GDB runs the image request with site packages disabled. Preserve the raw trace.
"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def sites(assembly, entry, calls):
    """Index the machine return address, so aliases of one C symbol stay distinct."""
    if not re.fullmatch(r"[A-Za-z_]\w*", entry, re.ASCII):
        raise ValueError("invalid entry")
    header = re.search(rf"^([0-9a-f]+) <{entry}>:$", assembly, re.M)
    if not header:
        raise ValueError("missing entry")
    base = int(header[1], 16)
    direct = re.findall(
        r"^\s*[0-9a-f]+:\s+callq?\s+([0-9a-f]+) <([A-Za-z_]\w*)>\n\s*([0-9a-f]+):",
        assembly, re.M | re.ASCII,
    )
    total = len(re.findall(r"^\s*[0-9a-f]+:\s+callq?\b", assembly, re.M))
    if (not calls or total != len(direct)
            or [name for _, name, _ in direct] != [op["function"] for op in calls]):
        raise ValueError("expected one direct call per audited operation in source order")
    return [(int(end, 16) - base, int(target, 16) - base) for target, _, end in direct]


def reconcile(calls, offsets, trace):
    if len(set(offsets)) != len(calls) or len(offsets) != len(calls):
        raise ValueError("ambiguous call sites")
    lookup = {offset: op["provider"] for offset, op in zip(offsets, calls)}
    # Exercise success, fail the first provider, then repeat on the same arena.
    if trace != offsets + offsets[:1] + offsets:
        raise ValueError("unexpected runtime call sequence or failed early return")
    return {
        "planned": dict(Counter(op["provider"] for op in calls)),
        "observed": dict(Counter(lookup[item] for item in trace[:len(offsets)])),
    }


def debugger(entry, targets):
    # Break on the real provider addresses. The pushed return address identifies
    # the caller even in stripped or frame-pointer-omitting builds.
    return f"""set pagination off
set confirm off
set breakpoint pending on
set print thread-events off
tbreak {entry}
run
python
base = int(gdb.parse_and_eval('(void *){entry}'))
class Provider(gdb.Breakpoint):
    def stop(self):
        caller = int(gdb.parse_and_eval('*(void **)$rsp')) - base
        callee = int(gdb.parse_and_eval('$pc')) - base
        print('CK_CALL', caller, callee, flush=True)
        return False
probes = [Provider('*%d' % (base + delta), internal=True) for delta in {sorted(set(targets))}]
end
tbreak {entry}
continue
stepi
python
# Disable tracing only while GDB forces the error at the first provider.
for probe in probes:
    probe.enabled = False
gdb.execute('tbreak *%d' % (base + {targets[0]}))
end
continue
python
print('CK_CALL', int(gdb.parse_and_eval('*(void **)$rsp')) - base, int(gdb.parse_and_eval('$pc')) - base, flush=True)
end
return (int)-1
python
for probe in probes:
    probe.enabled = True
end
continue
quit $_exitcode
"""


def probe(args):
    from .session_image import ImageEncoder

    image = args.image.read_bytes()
    with closing(ImageEncoder(args.encoder, args.decoder)) as encoder:
        if encoder.profile["identity"] != args.identity_sha256:
            raise ValueError("wrong encoder identity")
        before = encoder.encode(image).tobytes()
        try:
            encoder.encode(image)
        except RuntimeError as error:
            if str(error) != "image encoder failed":
                raise
            print("CK_ERROR", flush=True)
        else:
            raise RuntimeError("injected error did not propagate")
        if before != encoder.encode(image).tobytes():
            raise ValueError("encoder changed after recovery")
        print("CK_OUTPUT", hashlib.sha256(before).hexdigest(), flush=True)


def audit_image(args):
    if platform.machine() != "x86_64" or sys.platform != "linux":
        raise ValueError("return-address trace requires Linux x86-64")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "version/v8/scripts"))
    from audit_checked_entry_v8 import audit

    folder = args.encoder
    receipt = audit(folder, args.identity_sha256)
    entry = json.loads((folder / "circuit.json").read_text())["native_entry"]["function"]
    assembly = subprocess.check_output(
        ["objdump", "-d", "--no-show-raw-insn", "--disassemble=" + entry, str(folder / "generated.so")],
        text=True,
    )
    offsets = sites(assembly, entry, receipt["calls"])
    with TemporaryDirectory() as directory:
        script = Path(directory) / "trace.gdb"
        script.write_text(debugger(entry, [target for _, target in offsets]))
        proc = subprocess.run(
            ["gdb", "-nx", "-batch", "-iex", "set auto-load off", "-iex", "set debuginfod enabled off",
             "-x", str(script), "--args", sys.executable, "-S", "-u", "-m", "server.session_image_audit",
             str(args.decoder), str(folder), str(args.image), "--identity-sha256", args.identity_sha256, "--probe"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200,
        )
    events = [line for line in proc.stdout.splitlines() if line.startswith("CK_")]
    if (proc.returncode or events.count("CK_ERROR") != 1 or events.index("CK_ERROR") != len(offsets) + 1
            or not re.fullmatch(r"CK_OUTPUT [0-9a-f]{64}", events[-1])):
        raise RuntimeError(f"checked entry trace failed\n{proc.stdout[-1200:]}")
    trace = [tuple(map(int, line.split()[1:])) for line in events if line.startswith("CK_CALL ")]
    counts = reconcile(receipt["calls"], offsets, trace)
    return {**receipt, **counts, "entry": entry, "identity_sha256": args.identity_sha256,
            "generated_c_sha256": hashlib.sha256((folder / "generated.c").read_bytes()).hexdigest(),
            "input_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
            "output_sha256": events[-1].split()[1], "failure_propagated": True,
            "recovered": True, "runtime_events": events}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("decoder", "encoder", "image"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--identity-sha256", required=True)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        probe(args)
    else:
        print(json.dumps(audit_image(args), indent=2))
