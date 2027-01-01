"""Static checks for Python server entry points, including in clients and tests."""

import ast
from collections import Counter
import os
import re
import subprocess

# Only server-side imports. WebSocket, socket and asyncio clients remain usable.
FRAMEWORKS = (
    "fastapi", "starlette", "flask", "uvicorn", "gunicorn", "hypercorn",
    "http.server", "socketserver", "wsgiref.simple_server", "werkzeug.serving",
    "websockets.server", "websockets.asyncio.server", "websockets.sync.server",
    "aiohttp.web", "tornado.web", "sanic", "quart", "waitress",
)
CALLS = {
    "listen", "serve_forever", "start_server", "start_unix_server",
    "create_server", "create_unix_server", "run_app", "serve_tcp",
    "HTTPServer", "ThreadingHTTPServer", "TCPServer", "ThreadingTCPServer",
    "FastAPI", "Flask", "Starlette", "APIRouter", "WSGIServer",
}
# Skip parsing unrelated code, including archived scripts for other Python versions.
HINT = re.compile(rb"\b(?:" + b"|".join(re.escape(s.split(".")[0].encode())
                  for s in sorted(CALLS | set(FRAMEWORKS))) + rb"|grpc|asyncio|websockets|serve)\b")


def python_paths(root):
    if (root / ".git").exists():
        data = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root)
        paths = (root / os.fsdecode(name) for name in data.split(b"\0") if name)
    else:
        paths = root.rglob("*")
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix.lower() in {".py", ".pyw", ".pyi"}:
            yield path
        elif not path.suffix:
            with path.open("rb") as stream:
                if re.match(rb"#!.*python", stream.readline(256)):
                    yield path


def server_import(name):
    if name.split(".")[:2] in (["fastapi", "testclient"], ["starlette", "testclient"]):
        return False
    return any(name == module or name.startswith(module + ".") for module in FRAMEWORKS)


def listener_sites(source, filename):
    if not HINT.search(source):
        return
    tree = ast.parse(source, filename=filename)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                name = item.name
                if isinstance(node, ast.ImportFrom) and node.module:
                    name = node.module + "." + name
                aliases[item.asname or item.name] = name
                if server_import(name):
                    yield node.lineno, "import " + name
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            name = aliases.get(func.id, func.id)
        elif isinstance(func, ast.Attribute):
            parts = []
            while isinstance(func, ast.Attribute):
                parts.append(func.attr)
                func = func.value
            if isinstance(func, ast.Name):
                parts.append(aliases.get(func.id, func.id))
            name = ".".join(reversed(parts))
        else:
            continue
        if (name.split(".")[-1] in CALLS or name.endswith(".serve")
                or name in {"grpc.server", "grpc.aio.server", "uvicorn.run", "uvicorn.Server"}):
            yield node.lineno, name + "()"


def scan(root, frozen):
    counts = {}
    locations = {}
    for path in python_paths(root):
        rel = path.relative_to(root).as_posix()
        if rel in frozen:
            continue
        sites = Counter()
        for line, site in listener_sites(path.read_bytes(), rel):
            sites[site] += 1
            locations.setdefault((rel, site), []).append(line)
        if sites:
            counts[rel] = dict(sites)
    return counts, locations


def additions(previous, current):
    for path, sites in current.items():
        for site, count in sites.items():
            if count > previous.get(path, {}).get(site, 0):
                yield path, site
