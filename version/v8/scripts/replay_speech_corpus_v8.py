"""Replay retained, hash-pinned PCM16 utterances against a local generated worker.

Input JSONL rows have id, language, pcm (relative path), sha256 and reference.
No transcript, PCM path or audio is copied to the report.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from version.v8.scripts.compare_audio_transcription_quality_v8 import word_error_rate, words


def quality(reference, candidate):
    # Score code points after applying the same case and punctuation policy as WER.
    def characters(text):
        return " ".join("".join(words(text)))

    if not words(reference):
        raise ValueError("empty normalized reference")
    w = word_error_rate(reference, candidate)
    c = word_error_rate(characters(reference), characters(candidate))
    return {"word_errors": w["word_errors"], "words": w["reference_words"],
            "char_errors": c["word_errors"], "characters": c["reference_words"]}


def recognize(url, health, ident, language, pcm, chunk_bytes=0):
    http = health["http"]
    headers = {"Content-Type": http["pcm_media"], "X-CKE-Request-ID": ident,
               "X-CKE-Service-Instance-ID": health["service_instance_id"]}
    if chunk_bytes and not http.get("pcm_sessions"):
        raise ValueError("worker lacks PCM sessions")
    stride = chunk_bytes or len(pcm)
    previous = ([], [])
    for seq, offset in enumerate(range(0, len(pcm), stride)):
        final = offset + stride >= len(pcm)
        params = {"language": language}
        if chunk_bytes:
            params.update(chunk=seq, final=int(final))
        request = Request(url + http["post"] + "?" + urlencode(params),
                          pcm[offset:offset + stride], headers)
        with urlopen(request, timeout=120) as response:
            reply = json.load(response)
        if (reply["id"] != ident or reply["language"] != language or reply["complete"] is not final
                or reply["service_instance_id"] != health["service_instance_id"]
                or (chunk_bytes and reply["chunk"] != seq)):
            raise ValueError("incomplete or misattributed recognition")
        if chunk_bytes:
            current = reply["token_ids"], reply["frames"]
            if (len(current[0]) != len(current[1]) or
                    any(new[:len(old)] != old for old, new in zip(previous, current))):
                raise ValueError(f"changed committed prefix at {ident} chunk {seq}")
            previous = current
    return reply


def replay(manifest, port, chunk_bytes=0):
    if chunk_bytes < 0:
        raise ValueError("chunk size must be nonnegative")
    base = f"http://127.0.0.1:{port}"
    with urlopen(base + "/health", timeout=10) as response:
        health = json.load(response)
    http = health["http"]
    if http.get("pcm") != {"format": "s16le", "channels": 1, "rate": 16000}:
        raise ValueError("expected a 16 kHz mono s16le worker")
    results = {}
    totals = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        ident, language = item["id"], item["language"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ident) or ident in results:
            raise ValueError("invalid or duplicate utterance ID")
        if language not in http["languages"]:
            raise ValueError("unsupported language")
        path = (manifest.parent / item["pcm"]).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError("PCM path escapes corpus")
        with path.open("rb") as src:
            pcm = src.read(http["max_bytes"] + 1)
        if (not pcm or len(pcm) % 2 or len(pcm) > min(http["max_bytes"], 2 * http["max_frames"])
                or hashlib.sha256(pcm).hexdigest() != item["sha256"]):
            raise ValueError("invalid PCM size or digest")
        reply = recognize(base, health, ident, language, pcm)
        if chunk_bytes:
            streamed = recognize(base, health, ident, language, pcm, chunk_bytes)
            for key in ("token_ids", "frames", "text", "frame_ms", "generated_tokens"):
                if reply[key] != streamed[key]:
                    raise ValueError(f"{ident} streamed {key} differs from complete request")
        counts = quality(item["reference"], reply["text"])
        results[ident] = {"language": language, "sha256": item["sha256"], **counts}
        total = totals.setdefault(language, {"clips": 0})
        total["clips"] += 1
        for key, value in counts.items():
            total[key] = total.get(key, 0) + value
    if not results:
        raise ValueError("empty corpus")
    for total in totals.values():
        total.update(wer=total["word_errors"] / total["words"],
                     cer=total["char_errors"] / total["characters"])
    report = {"manifest_sha256": health["manifest_sha256"], "languages": totals, "clips": results}
    if chunk_bytes:
        report["verified_chunk_bytes"] = chunk_bytes
    return report


def endurance(manifest, port, chunk_bytes, seconds, pid, max_rss_kib):
    """Repeat bounded streams on a dedicated local worker with a peak RSS ceiling."""
    if min(chunk_bytes, seconds, pid, max_rss_kib) <= 0:
        raise ValueError("endurance needs positive chunk size, seconds, PID and RSS limit")
    proc = Path(f"/proc/{pid}")
    status = proc / "status"
    # The service binds IPv4 loopback. Do not certify memory of an unrelated PID.
    listeners = {f"socket:[{row[9]}]" for row in
                 (line.split() for line in (proc / "net/tcp").read_text().splitlines()[1:])
                 if row[1] == f"0100007F:{port:04X}" and row[3] == "0A"}
    if not any(str(fd.readlink()) in listeners for fd in (proc / "fd").iterdir()):
        raise ValueError("PID does not own the worker listener")

    def peak():
        line = next(line for line in status.read_text().splitlines() if line.startswith("VmHWM:"))
        value = int(line.split()[1])
        if value > max_rss_kib:
            raise ValueError(f"worker peak {value} KiB exceeds limit {max_rss_kib} KiB")
        return value

    def instance():
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as response:
            return json.load(response)["service_instance_id"]

    started = time.monotonic()
    worker = instance()
    initial = peak()
    baseline = None
    runs = 0
    while True:
        report = replay(manifest, port, chunk_bytes)
        if instance() != worker:
            raise ValueError("worker restarted during replay")
        if baseline is None:
            baseline = report
        if report != baseline:
            raise ValueError(f"quality changed in pass {runs + 1}")
        runs += 1
        highest = peak()
        elapsed = time.monotonic() - started
        if elapsed >= seconds:
            report["endurance"] = {"passes": runs, "elapsed_seconds": elapsed,
                                   "initial_peak_kib": initial, "peak_kib": highest,
                                   "limit_kib": max_rss_kib}
            return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--chunk-bytes", type=int, default=0,
                        help="also verify each PCM request as a sequence of chunks")
    parser.add_argument("--soak-seconds", type=int)
    parser.add_argument("--worker-pid", type=int)
    parser.add_argument("--max-rss-kib", type=int)
    args = parser.parse_args()
    soak = (args.soak_seconds, args.worker_pid, args.max_rss_kib)
    if any(x is not None for x in soak):
        if None in soak:
            parser.error("supply --soak-seconds, --worker-pid and --max-rss-kib together")
        report = endurance(args.manifest, args.port, args.chunk_bytes, *soak)
    else:
        report = replay(args.manifest, args.port, args.chunk_bytes)
    print(json.dumps(report, indent=2, sort_keys=True))
