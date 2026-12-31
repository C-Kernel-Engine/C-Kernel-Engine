"""Replay retained, hash-pinned PCM16 utterances against a local generated worker.

Input JSONL rows have id, language, pcm (relative path), sha256 and reference.
No transcript, PCM path or audio is copied to the report.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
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


def replay(manifest, port):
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
        request = Request(base + http["post"] + "?" + urlencode({"language": language}), pcm,
                          {"Content-Type": http["pcm_media"], "X-CKE-Request-ID": ident,
                           "X-CKE-Service-Instance-ID": health["service_instance_id"]})
        with urlopen(request, timeout=120) as response:
            reply = json.load(response)
        if (reply["id"] != ident or reply["language"] != language or not reply["complete"]
                or reply["service_instance_id"] != health["service_instance_id"]):
            raise ValueError("incomplete or misattributed recognition")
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
    return {"manifest_sha256": health["manifest_sha256"], "languages": totals, "clips": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.manifest, args.port), indent=2, sort_keys=True))
