"""Offline discovery and optional black-box replay for trusted Linux ASR releases."""
import argparse
import hashlib
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import platform
import socket
import subprocess
import tempfile
import time

SCHEMA = "cke.asr.gate.v1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def discover(root):
    manifest = json.loads((root / "manifest.json").read_text())
    route = manifest["http"]
    require(manifest["schema"] == "cke.native.worker.v1" and
            route["schema"] in ("cke.asr.capabilities.v1", "cke.whisper.capabilities.v1", "cke.tinyasr.capabilities.v1") and route["loopback"] is True,
            "expected a loopback ASR worker")
    require(route["post"].startswith("/") and route["max_bytes"] > 0, "invalid route")
    require(manifest["reports"] and all(path in manifest["sha256"] for path in
            ["inspection/circuit.json", *manifest["reports"]]), "missing inspection evidence")
    return manifest


def request(port, path, timeout, data=None, media="audio/wav", status=(200,)):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET" if data is None else "POST", path, data,
                     {"Content-Type": media, "X-CKE-Request-ID": "asr-gate"})
        response = conn.getresponse()
        require(response.status in status, f"unexpected status {response.status} on {path}")
        return json.loads(response.read()) if response.status == 200 else None
    finally:
        conn.close()


def compare(reply, cli, repl, phrase):
    text = reply["text"].strip()
    require(reply.get("complete") is True and text and phrase.casefold() in text.casefold(),
            "incomplete response or reference phrase missing")
    if cli.lstrip().startswith("{"):
        item = json.loads(cli)
        require(item["text"].strip() == text and all(reply.get(k) == item[k] for k in
                ("token_ids", "frames") if k in item), "CLI/HTTP mismatch")
        require([json.loads(line) for line in repl.splitlines() if line.strip()] == [item, item],
                "REPL mismatch")
    else:
        require(cli.strip().splitlines()[0].strip() == text, "CLI/HTTP mismatch")
        lines = [s.removeprefix("Audio>").strip() for s in repl.splitlines() if s.startswith("Audio>")]
        require([line for line in lines if line] == [text, text], "REPL mismatch")


def replay(root, manifest, args, result, cwd):
    from version.v8.scripts.compile_worker_v8 import check_native_payload
    check_native_payload(root)
    require(manifest["target"] == platform.machine(), "target architecture mismatch")
    require(sha(root / "SHA256SUMS") == args.trusted_sha256, "release inventory digest mismatch")
    listed = {line[66:] for line in (root / "SHA256SUMS").read_text().splitlines()}
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    require("worker" in listed and actual == listed | {"SHA256SUMS"}, "incomplete release inventory")
    subprocess.run(["sha256sum", "--quiet", "--strict", "-c", "SHA256SUMS"], cwd=root, check=True,
                   stdout=subprocess.DEVNULL)
    result["checks"].append("inventory")
    worker = str(root / "worker")
    env = {"PATH": "/nonexistent", "CK_NUM_THREADS": str(args.threads), "OMP_NUM_THREADS": str(args.threads)}

    def run(*cmd, lines=""):
        return subprocess.run([worker, *cmd], cwd=cwd, input=lines, capture_output=True, text=True,
                              env=env, check=True, timeout=args.timeout*3).stdout

    run("--verify")
    require(json.loads(run("--capabilities")) == manifest, "embedded manifest mismatch")
    result["checks"].append("embedded_manifest")
    route = manifest["http"]
    lang = ["--language", "en"] if route.get("language_required") else []
    post = route["post"] + ("?language=en" if lang else "")
    clips = [("wav", args.wav, "audio/wav"), ("g711", args.g711, "audio/wav"),
             ("mp3", args.mp3, "audio/mpeg")]
    require("audio/mpeg" in route["input_types"] and "mulaw" in route["wave_encodings"],
            "release lacks required codecs")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    start = time.monotonic()
    with subprocess.Popen([worker, "--server", "--port", str(port)], env=env, cwd=cwd,
                          stdout=subprocess.DEVNULL) as server:
        try:
            while True:
                require(server.poll() is None, "server exited")
                try:
                    health = request(port, "/health", 2)
                    break
                except OSError:
                    require(time.monotonic()-start < args.timeout, "readiness timeout")
                    time.sleep(.1)
            result["ready_seconds"] = round(time.monotonic()-start, 3)
            require(health["ready"] and health["http"] == route and
                    health["manifest_sha256"] == result["manifest_sha256"], "wrong running release")
            require(request(port, "/v1/capabilities", 5) == {key: health[key] for key in
                    ("service_instance_id", "http", "manifest_sha256")}, "discovery mismatch")
            result["checks"].append("live_discovery")
            for data, media, codes in [(b"RIFF", "audio/wav", (400,)),
                                       (b"bad", "application/octet-stream", (400, 415)),
                                       (bytes(route["max_bytes"]+1), "audio/wav", (413,))]:
                request(port, post, args.timeout, data, media, codes)
            result["checks"].append("rejections")
            for fmt, path, media in clips:
                result["active_format"] = fmt
                path = path.resolve()
                data = path.read_bytes()
                if fmt != "mp3":
                    require(data[:4] == b"RIFF" and data[8:16] == b"WAVEfmt " and
                            int.from_bytes(data[20:22], "little") in ((1,) if fmt == "wav" else (6, 7)),
                            "expected a canonical WAV fixture with matching encoding")
                else:
                    require(data.startswith(b"ID3") or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xfa"),
                            "expected an MP3 fixture")
                start = time.monotonic()
                answer = request(port, post, args.timeout, data, media)
                elapsed = time.monotonic()-start
                cli = run("--audio", str(path), *lang)
                repl = run("--repl", *lang, lines=f"{path}\n{path}\n/exit\n")
                compare(answer, cli, repl, args.phrase)
                result["formats"][fmt] = dict(input_sha256=sha(path), http_seconds=round(elapsed, 3),
                                              status="PASS")
            del result["active_format"]
            result["checks"].append("http_cli_repl")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--trusted-sha256", help="SHA256SUMS digest from trusted build host")
    for name in ("wav", "g711", "mp3"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--phrase")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    root = args.release.resolve()
    result = dict(schema=SCHEMA, status="BLOCKED", checks=[], formats={}, host=platform.machine())
    try:
        manifest = discover(root)
        result.update(circuit=manifest["circuit"], target=manifest["target"], http=manifest["http"],
                      manifest_sha256=sha(root / "manifest.json"), libraries=manifest["host_system_libraries"])
        if args.run:
            require(args.trusted_sha256 and args.phrase and args.phrase.strip() and
                    all(p and p.is_file() for p in (args.wav, args.g711, args.mp3)),
                    "supply trusted inventory digest, expected phrase and three fixture paths")
            require(0 < args.threads <= 256 and 0 < args.timeout <= 3600, "invalid replay budget")
            result.update(status="FAIL", requested_threads=args.threads)
            with tempfile.TemporaryDirectory() as directory:
                replay(root, manifest, args, result, directory)
            result["status"] = "PASS"
        else:
            result["status"] = "DISCOVERED"
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, HTTPException, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
    print(json.dumps(result, sort_keys=True))
    return {"PASS": 0, "DISCOVERED": 0, "BLOCKED": 2, "FAIL": 1}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
