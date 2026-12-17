"""Raw fixed-budget CKE workload replay. No generated text is executed."""
import argparse
import hashlib
import json
from pathlib import Path

from tests.sweep_mtp_pair import sweep

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("README.md", "src/runtime/checked_mtp_decode.c", "src/ck_threadpool.c",
           "src/kernels/attention_decode_append_checked.c", "include/ck_mtp_decode.h",
           "src/kernels/routed_softcapped_experts_checked.c", "src/kernels/linear_rows_checked.c",
           "version/v8/scripts/build_mtp_pair_v8.py", "include/ckernel_quant.h",
           "src/kernels/topk_kernels.c")


def workload(tokenizer, task, length):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    spec = json.loads((ROOT/"version/v8/test_assets/practical_speculation.json").read_text())
    if task == "summary":
        first, mid, last = spec["notes"]
        prefix = ids("Review these project documents and release notes.\n\n"+first+"\n\n")
        middle = ids("\n\n"+mid+"\n\n")
        suffix = ids("\n\n"+last+"\n\n"+spec["summary"]["instruction"]+"\n\nExecutive summary:\n")
    else:
        prefix = ids("Use these CKE project excerpts as background.\n\n")
        middle = []
        api = (ROOT/"include/ck_mtp_decode.h").read_text()
        request = ("Write a standalone C test using a deterministic mock target and draft. "
                   "Force a rejected proposal and verify correction, rollback and emitted token IDs. "
                   "Include assertions and output only C source.\n\n#include <assert.h>\n"
                   if task == "code" else
                   "Write a developer guide explaining the native MTP API, its KV cache ownership, "
                   "rejection handling and how to compare target-only latency with drafting. "
                   "Include a worked example.\n\n# Native MTP developer guide\n")
        suffix = ids("\n\nPublic API:\n"+api+"\n\n"+request)
    budget = length - len(prefix) - len(middle) - len(suffix)
    if budget <= 0:
        raise ValueError("prompt too small for this task")
    context = []
    for path in SOURCES:
        if len(context) >= budget:
            break
        context.extend(ids((ROOT/path).read_text()+"\n\n"))
    if len(context) < budget:
        raise ValueError("insufficient source material for requested length")
    return prefix + context[:budget//2] + middle + context[budget//2:budget] + suffix


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=("summary", "code", "docs"), required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--depths", type=int, nargs="+", default=[1])
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--profile-ops", action="store_true")
    args = parser.parse_args()
    ir = json.loads((args.bundle/"target/call.json").read_text())
    capacity = ir["config"]["context_length"]
    if args.prompt_tokens + args.count - 1 > capacity:
        parser.error(f"input and requested generation exceed pair capacity {capacity}")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    tokens = workload(tokenizer, args.task, args.prompt_tokens)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"prompt.txt").write_text(tokenizer.decode(tokens, skip_special_tokens=False))
    (args.output/"prompt.json").write_text(json.dumps(tokens))
    fingerprint = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    with (args.output/"runs.jsonl").open("x") as out:
        for row in sweep(args.bundle, tokens, [len(tokens)], args.depths, args.count,
                         args.threads, args.trials, packet_only=True, profile_ops=args.profile_ops):
            row.update(task=args.task, tokenizer_sha256=fingerprint, mode="raw_fixed_tokens",
                       completion=tokenizer.decode(row["tokens"], skip_special_tokens=False),
                       decode_tokens_s=args.count*1e9/(row["target_ns"] + row["draft_ns"]))
            print(json.dumps(row), file=out, flush=True)
            print(f'{args.task} depth={row["depth"]} wall={row["wall_ns"]/1e9:.2f}s '
                  f'decode={row["decode_tokens_s"]:.2f} tokens/s', flush=True)
    (args.output/"complete").touch()


if __name__ == "__main__":
    main()
