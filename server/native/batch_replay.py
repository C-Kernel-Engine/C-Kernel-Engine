"""Check cold, edited and overlapping requests on a disposable raw replay worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from uuid import uuid4

import httpx


def check(worker, expect_rewind):
    prefix = "The numbers are 1, 2, 3, 4, 5, 6, 7, 8, 9, "
    tasks = [(prefix + "10, 11, ", 6), (prefix + "20, 21, ", 6),
             ("Count from 10 to 100. 10, 11, 12, ", 54)]
    run = uuid4().hex

    def observe():
        return worker.get("/v1/cke/batch-observation").raise_for_status().json()

    def ask(index, owner):
        text, limit = tasks[index]
        body = dict(input=text, user=run + owner, temperature=0, max_output_tokens=limit)
        return worker.post("/v1/responses", json=body).raise_for_status().json()

    cold = [ask(i, f"cold{i}") for i in range(3)]

    def compare(result, index, fresh=True):
        for field in ("status", "output_text"):
            if result[field] != cold[index][field]:
                raise ValueError(f"isolated {field} mismatch for task {index}")
        for field in ("input_tokens", "output_tokens"):
            if result["usage"][field] != cold[index]["usage"][field]:
                raise ValueError(f"isolated {field} mismatch for task {index}")
        cache = result["performance"]["prefix_cache"]
        if fresh and (cache["reused_tokens"] or cache["previous_request_id"] is not None):
            raise ValueError("unexpected state reuse between owners")
        if cache["decode_prompt_rows"] + cache["reused_tokens"] != result["usage"]["input_tokens"]:
            raise ValueError("prompt row accounting mismatch")

    for i, result in enumerate(cold):
        compare(result, i)
    first = ask(0, "edit")
    compare(first, 0)
    with ThreadPoolExecutor(4) as pool:
        peer = pool.submit(ask, 2, "peer")
        deadline = time.monotonic() + 10
        while not observe()["active_slots"]:
            if peer.done() or time.monotonic() >= deadline:
                raise RuntimeError("peer missed overlap window")
            time.sleep(.003)
        edited = ask(1, "edit")
        compare(edited, 1, fresh=not expect_rewind)
        compare(peer.result(), 2)
        cache = edited["performance"]["prefix_cache"]
        if not edited["performance"]["shared_decode_steps"]:
            raise ValueError("no shared decode during edit")
        if expect_rewind:
            committed = first["performance"]["prefix_cache"]["committed_tokens"]
            if (cache["previous_request_id"] != first["id"] or
                    min(cache["reused_tokens"], cache["rewound_tokens"]) <= 0 or
                    cache["reused_tokens"] + cache["rewound_tokens"] != committed):
                raise ValueError("edited history did not resume its committed prefix")
        jobs = [pool.submit(ask, i % 2, f"queued{i}") for i in range(4)]
        for i, job in enumerate(jobs):
            compare(job.result(), i % 2)
    end = observe()
    if end["pending_requests"] or end["active_slots"] or end["poisoned"]:
        raise ValueError("worker did not drain cleanly")
    return dict(edit=cache, shared_edit_steps=edited["performance"]["shared_decode_steps"],
                queued_comparisons=len(jobs), worker=end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--expect-rewind", action="store_true")
    args = parser.parse_args()
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=120, trust_env=False) as client:
        print(json.dumps(check(client, args.expect_rewind), indent=2))
