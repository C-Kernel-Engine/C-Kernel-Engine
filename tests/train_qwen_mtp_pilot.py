"""Offline, full-vocabulary training and teacher-forced verification pilot."""

import argparse
import ctypes as C
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tests.capture_qwen_mtp_teacher import PINNED_HASHES, PROMPTS, REVISION, digest
from tests.mtp_training_fixture import DraftHead, Trainer, checked, initialize


def rows(ids, hidden, replay, start, eos, vocab, width):
    if type(start) is not int or start < 1 or ids.ndim != 1 or len(ids) < start + 2:
        raise ValueError("incomplete teacher request")
    checked(ids, (len(ids),), np.int32)
    checked(hidden, (len(ids) - start, width))
    checked(replay, (len(hidden),), np.int32)
    if (
        ids.min() < 0
        or ids.max() >= vocab
        or eos in ids[:-1]
        or not np.array_equal(replay, ids[start:])
    ):
        raise ValueError("invalid greedy suffix or stop boundary")
    return hidden[:-1], ids[start:-1], ids[start + 1 :]


def load(folder, *, prompts=PROMPTS):
    meta = json.loads((folder / "manifest.json").read_text())
    if (
        meta["hashes"] != PINNED_HASHES
        or meta["eos"] != 248044
        or meta["reference_revision"] != REVISION
        or meta["tap"] != "last_hidden_state"
        or meta["precision"] != "BF16"
        or meta["template"] != "raw"
        or [(r["split"], r["group"], r["prompt"]) for r in meta["requests"]] != prompts
    ):
        raise ValueError("teacher contract or source split changed")
    if digest(folder / "table.npy") != meta["table_sha256"]:
        raise ValueError("wrong vocabulary table")
    raw = np.load(folder / "table.npy", mmap_mode="r")
    checked(raw, (248320, 2560), np.uint16)
    table = (raw.astype(np.uint32) << 16).view(np.float32)
    table.setflags(write=False)
    requests = []
    for r in meta["requests"]:
        path = folder / (r["group"] + ".npz")
        if digest(path) != r["sha256"]:
            raise ValueError("teacher shard changed")
        with np.load(path) as archive:
            a = dict(archive)
        data = rows(
            a["ids"],
            a["hidden"],
            a["replay"],
            r["prompt_len"],
            meta["eos"],
            *table.shape,
        )
        checked(a["prefix"], (r["prompt_len"] - 1, table.shape[1]))
        requests.append((r, a, data))
    return meta, table, requests


def verify(lib, logits, candidate):
    checked(logits, (logits.size,))
    fn = lib.speculative_verify_greedy_f32
    fn.argtypes = [C.c_void_p, C.c_int, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int)]
    fn.restype = None
    accepted = C.c_int()
    committed = C.c_int()
    fn(
        logits.ctypes.data,
        len(logits),
        int(candidate),
        C.byref(accepted),
        C.byref(committed),
    )
    return accepted.value, committed.value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engine", type=Path, default=Path("build/libckernel_engine.so"))
    p.add_argument("--steps", type=int, default=5)
    args = p.parse_args()
    if not 1 <= args.steps <= 100:
        p.error("expected 1 to 100 updates")
    meta, table, requests = load(args.teacher)
    train = [data for r, a, data in requests if r["split"] == "train"]
    x, ids, y = [np.concatenate(v) for v in zip(*train)]
    vocab, width = table.shape
    rank = 32
    weights = initialize(width, rank, 42)
    args.out.mkdir(parents=True)
    head = Trainer(args.out / "train", len(ids), table, weights, args.engine)
    losses = []
    updates = []
    for i in range(args.steps):
        start = perf_counter()
        loss = head.train_step(x, ids, y, 0.001)
        losses.append(loss)
        updates.append(perf_counter() - start)
        print("update", i + 1, loss, updates[-1], flush=True)
    path = args.out / "head.npz"
    np.savez(path, **head.snapshot())
    head.close()
    with np.load(path) as saved:
        replay = DraftHead(args.out / "replay", 1, table, dict(saved), args.engine)
    report = {
        "scope": "teacher_forced_only",
        "rank": rank,
        "train_rows": len(ids),
        "losses": losses,
        "update_s": updates,
        "teacher_sha256": digest(args.teacher / "manifest.json"),
        "table_sha256": meta["table_sha256"],
        "artifact_sha256": digest(path),
        "parameters": sum(v.size for v in weights.values()),
        "requests": [],
    }
    for r, a, (hidden, tokens, labels) in requests:
        # Reconstruct the authoritative scores from the *next* hidden row.
        # No future row is available to predict().
        scores = np.empty((len(tokens), vocab), np.float32)
        replay.mm(a["hidden"][1:], table, scores, len(tokens), vocab, width, 1)
        bits = scores.view(np.uint32)
        bits[:] = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        if not np.array_equal(scores.argmax(1), labels):
            raise ValueError("BF16 teacher token mismatch")
        proposals = []
        elapsed = []
        generic_times = []
        peak = 0.0
        accepted = 0
        for i, label in enumerate(labels):
            output = {}
            # Alternate order to limit cache and clock bias.
            for generic in (False, True) if i % 2 else (True, False):
                start = perf_counter()
                logits = replay.predict(
                    hidden[i : i + 1], tokens[i : i + 1], generic=generic
                )
                proposal = int(logits.argmax())
                (generic_times if generic else elapsed).append(perf_counter() - start)
                output[generic] = (proposal, logits)
            candidate = output[False][0]
            if candidate != output[True][0]:
                raise ValueError("projection selection changed the proposed token")
            peak = max(peak, float(np.abs(output[True][1] - output[False][1]).max()))
            ok, committed = verify(replay.lib, scores[i], candidate)
            if committed != label:
                raise ValueError("verification changed teacher output")
            proposals.append(candidate)
            accepted += ok
        item = {
            "group": r["group"],
            "split": r["split"],
            "accepted": accepted,
            "positions": len(labels),
            "proposals": proposals,
            "proposal_s": elapsed,
            "generic_s": generic_times,
            "projection_max_abs": peak,
        }
        print(item, flush=True)
        report["requests"].append(item)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
