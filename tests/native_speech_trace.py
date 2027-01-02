"""Release evidence for native Linux workers. Trace private test fixtures only."""
from pathlib import Path
import re
import shutil
import time


def command(case, *args):
    tracer = shutil.which("strace")
    if not tracer:
        raise RuntimeError("native certification requires strace")
    directory = case.root / f"trace-{len(list(case.root.glob('trace-*')))}"
    directory.mkdir(mode=0o700)
    case.addCleanup(verify, directory, case.worker)
    # Detached tracer keeps Popen and termination attached to the server PID.
    return [tracer, "-D", "-ff", "-s", "4096", "-e",
            "trace=execve,execveat,open,openat,openat2", "-o", directory / "process",
            case.worker, *args]


def verify(directory, worker):
    # strace -D can flush slightly after waitpid.
    for _ in range(100):
        logs = [p.read_text(errors="replace").splitlines() for p in directory.glob("process.*")]
        if logs and all(lines and lines[-1].startswith("+++ ") for lines in logs):
            break
        time.sleep(.02)
    else:
        raise AssertionError("missing or incomplete native worker trace")
    launched = False
    root = worker.parent.resolve()
    for lines in logs:
        for line in lines:
            if not line.startswith(("execve", "open")):
                continue
            match = re.search(r'"([^"]*)"', line)
            if not match or "\\" in match[1] or line[match.end():].startswith("..."):
                raise AssertionError("ambiguous worker trace path")
            path = Path(match[1])
            if re.search(r"(^|/)(libpython|python[0-9.]*($|/))|\.(?:py[coz]?|whl|pyd|egg)$|/(?:site-packages|dist-packages|__pycache__)/", str(path), re.I):
                raise AssertionError("worker accessed Python")
            if line.startswith("execve"):
                if (not line.startswith("execve(") or not path.is_absolute()
                        or not path.resolve().is_relative_to(root)):
                    raise AssertionError("execution outside native package")
                with path.open("rb") as handle:
                    if handle.read(4) != b"\x7fELF":
                        raise AssertionError("non-ELF worker execution")
                launched |= path == worker and line.endswith("= 0")
    if not launched:
        raise AssertionError("worker launch missing from trace")
