"""Check generated Joey text decisions against logits from Base Labs' reference."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np


I32 = C.c_int32
F32 = C.c_float
PTR = C.c_void_p
SIZE = C.c_size_t
U64 = C.c_uint64


def bind(lib, name, args, result=C.c_int):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


def check(rc, operation):
    if rc != 0:
        raise RuntimeError(f"{operation} failed ({rc})")


def measure(lib, weights, reference, repeats, threads):
    set_threads = bind(lib, "ck_set_num_threads", [C.c_int], None)
    set_threads(threads)
    init = bind(lib, "ck_model_init", [C.c_char_p])
    close = bind(lib, "ck_model_free", [], None)
    reset = bind(lib, "ck_model_kv_cache_reset", [], None)
    block = bind(lib, "ck_model_decision_block", [PTR, C.c_int, PTR, C.c_int, PTR, PTR, PTR])
    slot_capacity = bind(lib, "ck_model_decision_slot_capacity", [])
    default = bind(lib, "ck_model_sequence_state_default", [], U64)
    bind_instance = bind(lib, "ck_model_sequence_checkpoint_bind_instance", [U64, U64])
    requirements = bind(lib, "ck_model_sequence_checkpoint_requirements", [C.POINTER(SIZE), C.POINTER(SIZE)])
    save = bind(lib, "ck_model_sequence_checkpoint_save", [U64, PTR, SIZE])
    restore = bind(lib, "ck_model_sequence_checkpoint_restore", [U64, PTR, SIZE])
    check(init(str(weights.resolve()).encode()), "model initialization")
    try:
        check(bind_instance(92, 1), "bind checkpoint instance")
        size, align = SIZE(), SIZE()
        check(requirements(C.byref(size), C.byref(align)), "prefix checkpoint requirements")
        arena = C.create_string_buffer(size.value + align.value - 1)
        checkpoint = (C.addressof(arena) + align.value - 1) & -align.value
        handle = default()
        prefix_len = reference["prefix_tokens"]
        branches = reference["branches"]
        encode = bind(lib, "ck_model_encode_prompt_ids", [C.c_char_p, C.c_int, PTR, C.c_int])
        tokenizer_checked = 0
        for row in branches:
            if "rendered_prompt" in row:
                prompt = row["rendered_prompt"].encode("utf-8")
                ids = (I32 * (len(prompt) + 2))()
                count = encode(prompt, len(prompt), ids, len(ids))
                if count < 0:
                    raise RuntimeError(f"native prompt tokenizer returned {count}")
                np.testing.assert_array_equal(list(ids)[:count], row["tokens"], err_msg=row["name"])
                tokenizer_checked += 1
        prefix = branches[0]["tokens"][:prefix_len]
        if not prefix or any(row["tokens"][:prefix_len] != prefix or len(row["tokens"]) <= prefix_len for row in branches):
            raise ValueError("expected a nonempty exact shared prefix and a suffix for each branch")
        prefix_ids = (I32 * len(prefix))(*prefix)
        questions = [(row, (I32 * (len(row["tokens"]) - prefix_len))(*row["tokens"][prefix_len:]),
                      (I32 * len(row["slot_ids"]))(*row["slot_ids"])) for row in branches]

        def run(shared):
            start = time.perf_counter()
            if shared:
                reset()
                check(block(prefix_ids, len(prefix_ids), None, 0, None, None, None), "prefix")
                check(save(handle, checkpoint, size.value), "save prefix")
            results = []
            for row, suffix, slots in questions:
                if shared:
                    check(restore(handle, checkpoint, size.value), "restore prefix")
                else:
                    reset()
                    check(block(prefix_ids, len(prefix_ids), None, 0, None, None, None), "independent prefix")
                logits, probs = (F32 * len(slots))(), (F32 * len(slots))()
                check(block(suffix, len(suffix), slots, len(slots), logits, probs, None), row["name"])
                results.append((list(logits), list(probs)))
            return time.perf_counter() - start, results

        independent = run(False)[1]
        shared = run(True)[1]
        # The last shared run retained the prefix checkpoint. Reject an invalid
        # request before it can modify output, token position, KV or recurrent state.
        row, suffix, slots = questions[-1]
        capacity = slot_capacity()
        if not len(slots) <= capacity < 2**31 - 1:
            raise ValueError("invalid exported slot capacity for the fixture")
        check(restore(handle, checkpoint, size.value), "restore before rejected request")
        snapshot = (C.c_ubyte * size.value).from_address(checkpoint)
        digest = hashlib.sha256(snapshot).digest()
        invalid_slots = (I32 * (capacity + 1))(*([slots[0]] * (capacity + 1)))
        sentinel = np.full(capacity + 1, -137., dtype=np.float32)
        invalid_logits, invalid_probs = sentinel.copy(), sentinel.copy()
        status = block(suffix, len(suffix), invalid_slots, len(invalid_slots),
                       invalid_logits.ctypes.data, invalid_probs.ctypes.data, None)
        if status != -1:
            raise AssertionError(f"over-capacity request returned {status}")
        np.testing.assert_array_equal(invalid_logits, sentinel)
        np.testing.assert_array_equal(invalid_probs, sentinel)
        check(save(handle, checkpoint, size.value), "inspect rejected request state")
        if hashlib.sha256(snapshot).digest() != digest:
            raise AssertionError("rejected decision request mutated sequence state")

        # Select the last, third-last, ... options in that order. The expected
        # logits come from the serving reference. Renormalize over just this subset.
        indices = list(range(len(slots) - 1, -1, -2))
        subset = (I32 * len(indices))(*(slots[i] for i in indices))
        selected_logits, selected_probs = (F32 * len(subset))(), (F32 * len(subset))()
        check(block(suffix, len(suffix), subset, len(subset), selected_logits,
                    selected_probs, None), "score reordered subset")
        np.testing.assert_array_equal(selected_logits[:], np.asarray(shared[-1][0])[indices])
        reference_logits = np.asarray(row["logits"], dtype=np.float64)[indices]
        reference_probs = np.exp(reference_logits - reference_logits.max())
        reference_probs /= reference_probs.sum()
        subset_report = dict(slots=subset[:], max_logit_error=float(np.max(
            np.abs(selected_logits[:] - reference_logits))), max_probability_error=float(
            np.max(np.abs(selected_probs[:] - reference_probs))))
        rows = []
        for row, actual, isolation in zip(branches, shared, independent):
            np.testing.assert_array_equal(actual, isolation, err_msg=row["name"] + " shared prefix")
            expected = row["probabilities"]
            error = float(np.max(np.abs(np.asarray(actual[1]) - expected)))
            rows.append(dict(name=row["name"], logits=actual[0], probabilities=actual[1],
                             labels=row["labels"], max_probability_error=error,
                             max_logit_error=float(np.max(np.abs(np.asarray(actual[0]) - row["logits"]))),
                             top_choice_matches=int(np.argmax(actual[1])) == int(np.argmax(expected))))
        perf = {}
        for mode, shared_mode in (("independent", False), ("shared", True)):
            values = []
            for _ in range(repeats):
                elapsed, _ = run(shared_mode)
                values.append(elapsed)
                print(f"{mode} request: {elapsed:.3f} seconds", flush=True)
            perf[mode] = dict(runs_seconds=values, median_seconds=statistics.median(values))
        return dict(threads=threads, branches=rows, prefix_tokens=prefix_len,
                    shared_prefix_matches=True, rejected_request_preserves_state=True,
                    slot_capacity=capacity, reordered_subset=subset_report, tokenized_branches=tokenizer_checked, benchmark=perf)
    finally:
        close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--probability-atol", type=float, default=.01)
    parser.add_argument("--logit-atol", type=float, default=.25)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("threads and repeats must be positive")
    report = measure(C.CDLL(str(args.library.resolve())), args.weights,
                     json.loads(args.reference.read_text()), args.repeats, args.threads)
    report["passed"] = all(row["top_choice_matches"] and row["max_probability_error"] <= args.probability_atol
                           and row["max_logit_error"] <= args.logit_atol for row in report["branches"])
    subset = report["reordered_subset"]
    report["passed"] &= (subset["max_probability_error"] <= args.probability_atol
                         and subset["max_logit_error"] <= args.logit_atol)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
