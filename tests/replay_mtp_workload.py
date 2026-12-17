"""Raw bounded CKE workload replay. No generated text is executed."""
import argparse
import hashlib
import json
import os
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


def placement(policy, allowed, root=Path("/sys/devices/system/cpu")):
    """Choose only CPUs allowed by the caller. Keep one sibling per core."""
    if policy == "inherit":
        return sorted(allowed)
    domains = {}
    seen = set()
    for cpu in sorted(allowed):
        base = root / f"cpu{cpu}"
        core = (base/"topology/thread_siblings_list").read_text().strip()
        if core in seen:
            continue
        seen.add(core)
        domain = "all"
        if policy == "largest-l3":
            caches = [path for path in (base/"cache").glob("index*")
                      if (path/"level").read_text().strip() == "3"]
            if len(caches) != 1:
                raise ValueError(f"cannot identify L3 for CPU {cpu}")
            domain = (caches[0]/"shared_cpu_list").read_text().strip()
        domains.setdefault(domain, []).append(cpu)
    return max(domains.values(), key=len)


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
    parser.add_argument("--threads", type=int)
    parser.add_argument("--placement", choices=("inherit", "physical", "largest-l3"), default="inherit")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--profile-ops", action="store_true")
    parser.add_argument("--eos", type=int, nargs="+", default=[], help="checkpoint stop IDs")
    parser.add_argument("--adaptive", action="store_true", help="also compare native cost-based depth control")
    args = parser.parse_args()
    mask = placement(args.placement, os.sched_getaffinity(0))
    if args.threads is None:
        args.threads = len(mask)
    if not 1 <= args.threads <= len(mask):
        parser.error(f"choose 1 to {len(mask)} threads for this CPU mask")
    os.sched_setaffinity(0, mask)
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
                         args.threads, args.trials, packet_only=True, profile_ops=args.profile_ops,
                         eos=args.eos, adaptive=args.adaptive):
            visible = row["tokens"][:-1] if row["stopped"] else row["tokens"]
            row.update(task=args.task, cpu_mask=mask, placement=args.placement, tokenizer_sha256=fingerprint, mode="raw_eos" if args.eos else "raw_fixed_tokens",
                       stop_ids=args.eos, content_tokens=len(visible),
                       completion=tokenizer.decode(visible, skip_special_tokens=False),
                       decode_tokens_s=len(visible)*1e9/(row["target_ns"] + row["draft_ns"]))
            print(json.dumps(row), file=out, flush=True)
            print(f'{args.task} depth={row["depth"]} adaptive={row["adaptive"]} wall={row["wall_ns"]/1e9:.2f}s '
                  f'decode={row["decode_tokens_s"]:.2f} tokens/s', flush=True)
    (args.output/"complete").touch()


if __name__ == "__main__":
    main()
