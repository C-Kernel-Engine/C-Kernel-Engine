"""Force native errors in a real text session, then verify the next request.

Run as a module on Linux with GDB. The debugger is used for testing only.
The generated library, session and checkpoint are identical to a normal run.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .session_v8 import SessionError, SessionV8, stop_reason_name


ENTRIES = ("format_chat", "encode_text", "forward", "decode")


def exercise(bundle, fixture):
    expected = fixture["output"]
    if not expected or fixture.get("max_tokens", 16) < 2:
        raise ValueError("use a nonempty fixture with a budget for at least two tokens")
    with closing(SessionV8.open(bundle)) as session:
        for entry in (*ENTRIES, "recovery"):
            tokens = []
            try:
                result = session.generate(
                    fixture.get("system"), fixture["prompt"], temperature=0, top_p=1,
                    max_tokens=fixture.get("max_tokens", 16),
                    on_token=lambda token, piece: tokens.append(token),
                )
            except SessionError as error:
                committed = expected[:1] if entry == "decode" else []
                if entry == "recovery" or error.status != -7 or tokens != committed:
                    raise
                print(f"CK_TEST caught {entry}", flush=True)
            else:
                if entry != "recovery":
                    raise RuntimeError(f"{entry} did not reach the caller as an error")
                if (tokens != expected or result["prompt_tokens"] != len(fixture["ids"])
                        or stop_reason_name(result["stop_reason"]) != fixture.get("stop_reason", "eos")):
                    raise RuntimeError(f"recovery mismatch {result} {tokens}")
                print("CK_TEST recovered", flush=True)


def check(bundle, fixture):
    commands = ["set confirm off", "set breakpoint pending on", "set print thread-events off"]
    events = []
    for index, entry in enumerate(ENTRIES, 1):
        commands.extend([
            f"tbreak ck_model_{entry}", "commands", "silent",
            f'printf "CK_TEST inject {entry}\\n"', "return (int)-1", "continue", "end",
        ])
        if entry == "encode_text":
            # Both requests count the raw user text before applying the template.
            # Fail the actual formatted encoding on the second request.
            commands.append(f"ignore {index} 2")
        events.extend([f"CK_TEST inject {entry}", f"CK_TEST caught {entry}"])
    events.append("CK_TEST recovered")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "inject.gdb"
        path.write_text("\n".join([*commands, "run", "quit $_exitcode", ""]))
        run = subprocess.run(
            ["gdb", "-nx", "-batch", "-iex", "set auto-load off", "-iex", "set debuginfod enabled off",
             "-x", str(path), "--args", sys.executable, "-S", "-u", "-m", "server.session_failure_acceptance",
             str(bundle), str(fixture), "--exercise"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900,
        )
    observed = [line for line in run.stdout.splitlines() if line.startswith("CK_TEST ")]
    if run.returncode or observed != events:
        raise RuntimeError(f"incomplete fault trace\n{run.stdout}")
    print("\n".join(observed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--exercise", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.exercise:
        exercise(args.bundle, json.loads(args.fixture.read_text()))
    else:
        check(args.bundle, args.fixture)
