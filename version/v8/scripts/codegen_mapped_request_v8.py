"""Lower a typed mapped request to a single C entry with checked stage calls."""

import re
from version.v8.scripts.generated_composition_contract_v8 import (
    audit_generated_composition,
)
from version.v8.scripts.mapped_graph_v8 import stages
from version.v8.scripts.performance_planner_v8 import routed_mapping_plan


def select(rule, cfg, index, policy):
    if isinstance(rule, str):
        return rule
    if "period" in rule:
        return rule["other" if (index + 1) % cfg[rule["period"]] else "last"]
    if "limits" in rule:
        return rule[
            "clamped" if policy == "config" and cfg[rule["limits"]][index] else "normal"
        ]
    return rule["first" if index < cfg[rule["before"]] else "rest"]


def positive(n):
    if type(n) is not int or not 0 < n < 2**31:
        raise ValueError("invalid dimension")
    return n


def port(stage, ptr, name):
    e = stage.slots[name]
    return f"{ptr}+{e['abs_offset']}", e["size"], e["dtype"]


def require(value, size, dtype):
    if value[1:] != (size, dtype):
        raise ValueError(f"port mismatch {value} expected {size} {dtype}")
    return value[0]


def _feedback(pred, target, error):
    return f"""memcpy(&{target},{pred},4);
    if({target}<0||{target}>=V){{{error}}}"""


def _commit(dst, src, size):
    return f"memcpy({dst},{src},{size});"


def _token(previous):
    return f"int32_t position=t,token=t<prompt_n?prompt[t]:{previous};"


def resident_source(graph, slots, arena_size, writable, tokens, steps, capacity):
    """Lower a resident checked stage with declared recurrent ports to one request."""
    from math import prod

    request = graph["request"]
    entry = graph["native_entry"]["function"]
    if not re.fullmatch(r"[A-Za-z_]\w*", entry, re.ASCII):
        raise ValueError("invalid entry")
    if (
        not tokens
        or not len(tokens) <= positive(steps) <= positive(capacity)
        or any(type(v) is not int or not -(2**31) <= v < 2**31 for v in tokens)
    ):
        raise ValueError("invalid request length or prompt")
    if type(arena_size) is not int or not 0 <= writable < arena_size < 2**63:
        raise ValueError("invalid arena")
    ops = graph["block_types"]["block"]["body"]["ops"]
    external = set()
    producers = {}
    for i, op in enumerate(ops):
        ports = op["graph_slots"]
        external.update(
            v[9:] for v in ports["inputs"].values() if v.startswith("external:")
        )
        for name in ports["outputs"].values():
            if name in producers:
                raise ValueError("duplicate producer")
            producers[name] = i
    states = graph["state_transitions"]
    inputs = [request["token"], request["position"], *request["iota"], *states]
    outputs = [request["prediction"], request["logits"], *states.values()]
    if (
        external != set(inputs)
        or not set(outputs) <= producers.keys()
        or external.intersection(producers)
    ):
        raise ValueError("incomplete request bindings")
    if len(set(inputs + outputs)) != len(inputs + outputs):
        raise ValueError("duplicate request binding")
    spans = []
    for k in inputs + outputs:
        item = slots[k]
        start, n = item["abs_offset"], item["size"]
        shape = graph["activation_buffers"][k]["shape"]
        if (
            type(start) is not int
            or type(n) is not int
            or not writable <= start <= arena_size - n
            or start % 4
            or n <= 0
            or item["dtype"] not in ("fp32", "i32")
            or not all(type(d) is int and d > 0 for d in shape)
            or n != 4 * prod(shape)
        ):
            raise ValueError("invalid arena slot " + k)
        spans.append((start, start + n))
    spans.sort()
    if any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
        raise ValueError("overlapping request ports")

    def ptr(name):
        return f"arena+{slots[name]['abs_offset']}"

    def scalar(role):
        k = request[role]
        return require((ptr(k), slots[k]["size"], slots[k]["dtype"]), 4, "i32")

    init = []
    for k in request["iota"]:
        count = positive(slots[k]["size"] // 4)
        if slots[k]["dtype"] != "i32":
            raise ValueError("invalid index buffer")
        init.append(f"for(int32_t j=0;j<{count};j++)memcpy({ptr(k)}+4*(size_t)j,&j,4);")
    commits = []
    for old, new in states.items():
        writer = ops[producers[new]]["graph_slots"]
        if (
            "external:" + old not in writer["inputs"].values()
            or graph["activation_buffers"][old]["shape"]
            != graph["activation_buffers"][new]["shape"]
            or slots[old]["dtype"] != slots[new]["dtype"]
        ):
            raise ValueError("incompatible state transition")
        commits.append(_commit(ptr(old), ptr(new), slots[old]["size"]))
    logits = request["logits"]
    if slots[logits]["dtype"] != "fp32":
        raise ValueError("invalid logits")
    prediction_op = ops[producers[request["prediction"]]]
    if logits not in prediction_op["graph_slots"]["inputs"].values():
        raise ValueError("prediction must consume the declared logits")
    vocab = positive(slots[logits]["size"] // 4)
    return f"""#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
extern int {entry}(uint8_t *,size_t);
static double seconds(clockid_t clock) {{
    struct timespec ts;
    clock_gettime(clock,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}}
int ck_generated_request(uint8_t *arena,size_t size) {{
    if(!arena||size!={arena_size})return 1;
    enum {{V={vocab}}};
    const int32_t prompt[]={{{",".join(map(str, tokens))}}};
    const size_t prompt_n=sizeof prompt/sizeof prompt[0];
    int32_t next=0;
    {chr(10).join(init)}
    for(size_t t=0;t<{steps};t++){{
        struct rusage before,after;
        getrusage(RUSAGE_SELF,&before);
        double wall=seconds(CLOCK_MONOTONIC),cpu=seconds(CLOCK_PROCESS_CPUTIME_ID);
        {_token("next")}
        memcpy({scalar("token")},&token,4);
        memcpy({scalar("position")},&position,4);
        int status={entry}(arena,size);
        if(status){{fprintf(stderr,"step %zu failed (%d)\\n",t,status);return 3;}}
        {_feedback(scalar("prediction"), "next", "return 3;")}
        {chr(10).join(commits)}
        wall=seconds(CLOCK_MONOTONIC)-wall;
        cpu=seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu;
        getrusage(RUSAGE_SELF,&after);
        if(fwrite({ptr(logits)},sizeof(float),V,stdout)!=V)return 4;
        fprintf(stderr,"step %zu %d %d %.9f %.9f %ld %ld\\n",t,token,next,wall,cpu,
            after.ru_inblock-before.ru_inblock,after.ru_maxrss);
    }}
    return fflush(stdout)!=0;
}}
"""


def compile_resident_request(folder, graph, config, entries, files, tokens, steps):
    """Bind a checked graph to read-only file ranges and a fresh activation arena."""
    import json
    import mmap
    import subprocess
    from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph

    circuit = folder / "circuit.json"
    circuit.write_text(json.dumps(graph))
    source = dict(config=config, entries=entries, template=graph, quant_summary={})
    layout, *_ = compile_native_graph(folder, source, circuit, emit_object=True)
    mem = layout["memory"]
    actual = {
        e["name"]: (e["abs_offset"], e["size"]) for e in mem["weights"]["entries"]
    }
    if actual != {e["name"]: (e["file_offset"], e["size"]) for e in entries}:
        raise ValueError("compiler layout disagrees with checkpoint")
    base = mem["arena"]["activations_base"]
    size = mem["arena"]["total_size"]
    end = 0
    mappings = []
    for fd, start, n in files:
        if (
            not all(type(x) is int and x >= 0 for x in (fd, start, n))
            or not n
            or start % mmap.PAGESIZE
            or start < end
            or start + n > base
        ):
            raise ValueError("invalid file extent")
        end = start + n
        mappings.append(
            f"if(mmap(arena+{start},{n},PROT_READ,MAP_PRIVATE|MAP_FIXED,{fd},0)==MAP_FAILED)return 2;"
        )
    slots = {v["name"]: v for v in mem["activations"]["buffers"]}
    code = resident_source(
        graph, slots, size, base, tokens, steps, config["max_seq_len"]
    )
    writable = base // mmap.PAGESIZE * mmap.PAGESIZE
    code += f"""
int main(void){{
    uint8_t *arena=mmap(NULL,{size},PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(arena==MAP_FAILED)return 1;
    {chr(10).join(mappings)}
    if(mprotect(arena+{writable},{size - writable},PROT_READ|PROT_WRITE))return 2;
    return ck_generated_request(arena,{size});
}}
"""
    (folder / "request.c").write_text(code)
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "request.c",
            "generated.o",
            "-Wl,--gc-sections",
            "-lm",
            "-lpthread",
            "-ldl",
            "-o",
            "run",
        ],
        cwd=folder,
        check=True,
    )


def lower(spec, cfg, loaded, policy, fmt, steps, budget):
    graph = spec["request"]
    dims = {k: positive(cfg[v]) for k, v in graph["dimensions"].items()}
    depth, experts, top = dims["depth"], dims["experts"], dims["top_k"]
    vocab = positive(spec["geometry"]["vocab"])
    if (
        top > experts
        or depth * experts >= 2**30
        or policy not in ("config", "publisher")
    ):
        raise ValueError("invalid request geometry or policy")
    capacities = {
        positive(loaded[name].graph["activation_buffers"][key]["shape"][0])
        for name, decl in spec["stages"].items()
        for key in decl.get("append", {})
    }
    if len(capacities) != 1 or positive(steps) > min(capacities):
        raise ValueError("invalid context length")
    capacity = min(capacities)
    mixed = any(
        w["dtype"] in ("Q4_K", "Q6_K")
        for s in loaded.values()
        for w in s.weights.values()
    )
    for decl in stages(spec, capacity, None if fmt == "fp8" else fmt, mixed):
        if decl.g.finish().circuit != loaded[decl.name].graph:
            raise ValueError(
                f"stage does not match circuit or requested format: {decl.name}"
            )
    ir = dict(ops=[], tensors={})
    boundaries = []
    producers = {}

    def record(inputs, outputs):
        # Use the same bound ports as the emitted copies. A routed fold consumes
        # the whole route vector and produces only its final accumulator.
        op = f"request_{len(ir['ops'])}"
        flow = dict(inputs={}, outputs={})
        for key, value in inputs.items():
            if value is None or value[0].startswith("&"):
                continue
            producer, ref = producers[value]
            flow["inputs"][key] = ref
            boundaries.append(
                dict(producer=producer, consumer=op, tensor=ref["tensor"])
            )
        for key, value in outputs.items():
            _, size, dtype = value
            count, rem = divmod(size, dict(fp32=4, i32=4, bf16=2)[dtype])
            if rem:
                raise ValueError("unaligned activation")
            name = op + "." + key
            ref = dict(tensor=name, shape=[count], dtype=dtype, numel=count)
            ir["tensors"][name] = dict(kind="activation", **ref)
            producers[value] = op, ref
            flow["outputs"][key] = ref
        ir["ops"].append(
            dict(op=op, phase="forward", dataflow=flow, stage=nodes[-1]["stage"])
        )

    code = []
    emit = code.append
    commits = []
    nodes = []
    fixed = []
    groups = {}
    scratch = set()
    names = list(loaded)

    def bind(name, key=None):
        s = loaded[name]
        idx = names.index(name)
        ptr = f"p{len(nodes)}"
        nodes.append(dict(stage=name, bank=key))
        if key is None:
            scratch.add(idx)
            emit(f"byte *{ptr}=st[{idx}].arena;")
        elif key != "*":
            if not re.fullmatch("[A-Za-z0-9_-]{1,15}", key):
                raise ValueError("invalid bank key")
            emit(
                f'byte *{ptr}=bind_bank(banks+{len(fixed)},st+{idx},dir,"{key}",r);if(!{ptr})goto done;'
            )
            fixed.append(s.size)
        if key and (
            s.size < 32
            or any(
                e["abs_offset"] < 32
                for e in [
                    *s.weights.values(),
                    *(s.slots[k] for k in s.external | s.outputs),
                ]
            )
        ):
            raise ValueError("bank overlaps identity tag")
        return s, ptr, idx

    def call(s, p, idx, inputs):
        if set(inputs) != s.external:
            raise ValueError(f"incomplete or extra bindings for {s.name}")
        for k, value in inputs.items():
            if value is None:
                continue
            dst, n, dtype = port(s, p, k)
            src = require(value, n, dtype)
            emit(f"memcpy({dst},{src},{n});")
        emit(f"if(invoke(st+{idx},{p},r))goto done;")
        outputs = {k: port(s, p, k) for k in sorted(s.outputs)}
        if nodes[-1]["bank"] != "*":
            record(inputs, outputs)
        return outputs

    entry = graph["input"]
    s, p, idx = bind(entry["stage"])
    table = s.weights[entry["table"]]
    stride, rem = divmod(table["size"], vocab)
    if rem or not stride:
        raise ValueError("table stride")
    emit(f"if(gather_row(dir,token,{p}+{table['abs_offset']},{stride}))goto done;")
    hidden = call(s, p, idx, {entry["token"]: ("&token", 4, "i32")})[entry["output"]]
    for i in range(depth):
        refs = {"$hidden": hidden}
        emit(f"rc={-100 - i};")
        for item in graph["body"]:
            if ("before" in item and i >= cfg[item["before"]]) or (
                "since" in item and i < cfg[item["since"]]
            ):
                continue
            name = select(item["stage"], cfg, i, policy)
            red = item.get("reduce")
            key = "*" if red else f"{item['bank']}-{i}" if "bank" in item else None
            s, p, idx = bind(name, key)
            nodes[-1].update(layer=i, id=item["id"])
            inputs = {
                k: refs[select(v, cfg, i, policy)] for k, v in item["inputs"].items()
            }
            decl = spec["stages"][name]
            append = decl.get("append", {})
            if not set(append) <= set(decl["states"]):
                raise ValueError("unknown state")
            for k, v in decl["states"].items():
                if not key or red or v not in s.outputs or k in inputs:
                    raise ValueError("invalid state")
                dst, n, dtype = port(s, p, k)
                src = require(port(s, p, v), n, dtype)
                if k in append:
                    pos = append[k]
                    if pos != item.get("position") or n % capacity:
                        raise ValueError("invalid append")
                    inputs[pos] = ("&position", 4, "i32")
                    n //= capacity
                    dst += f"+t*{n}"
                    src += f"+t*{n}"
                inputs[k] = None
                commits.append(_commit(dst, src, n))
            if red:
                if (
                    i in groups
                    or red["order"] != "ascending_id"
                    or len(f"{i}-{experts - 1}") >= 16
                ):
                    raise ValueError("unsupported reduction")
                group = len(groups)
                groups[i] = s.size
                ids = require(refs[red["ids"]], 4 * top, "i32")
                weights = require(refs[red["weights"]], 4 * top, "fp32")
                init, n, dtype = refs[red["initial"]]
                carry = f"carry{i}"
                emit(f"""byte *{carry}={init};
                {{double start_group=now();int order[TOP],*ids=r->ids[{i}];
                memcpy(ids,{ids},sizeof(int)*TOP);
                if(order_group(ids,order))goto done;
                Bank *group=banks+FIXED+{group}*EXPERTS;
                reserve_group(group,resident+{group},limit,ids,t,r);
                for(int j=0;j<TOP;j++){{
                int rank=order[j],id=ids[rank];char key[32];
                snprintf(key,sizeof key,"{i}-%d",id);
                byte *{p}=bind_bank(group+id,st+{idx},expert_dir,key,r);
                if(!{p})goto done;""")
                fold = dict(
                    inputs,
                    ids=refs[red["ids"]],
                    routes=refs[red["weights"]],
                    initial=refs[red["initial"]],
                )
                inputs[red["carry"]] = (carry, n, dtype)
                inputs[red["gain"]] = (weights + "+4*rank", 4, "fp32")
                result = red["result"]
                src = require(call(s, p, idx, inputs)[result], n, dtype)
                emit(f"{carry}={src};}}r->expert_seconds+=now()-start_group;}}")
                outputs = {result: (carry, n, dtype)}
                record(fold, outputs)
            else:
                outputs = call(s, p, idx, inputs)
            for k, val in outputs.items():
                ref = item["id"] + "." + k
                if ref in refs:
                    raise ValueError("duplicate producer")
                refs[ref] = val
        hidden = refs[graph["output"]]
    head = graph["head"]
    emit("rc=-4;")
    s, p, idx = bind(head["stage"], head["bank"])
    out = call(s, p, idx, {head["input"]: hidden})
    pred = require(out[head["prediction"]], 4, "i32")
    scores = require(out[head["logits"]], vocab * 4, "fp32")
    emit(f"""{_feedback(pred, "r->next", "goto done;")}
    memcpy(logits+t*V,{scores},(size_t)V*4);
    if(t+1<steps){{{chr(10).join(commits)}}}""")
    composition = dict(
        ir=ir,
        boundaries=boundaries,
        output=producers[out[head["prediction"]]][1]["tensor"],
        codegen_report=dict(skipped_ops=[]),
    )
    audit = audit_generated_composition(**composition)
    if audit["structural"] != "PASS":
        raise ValueError(audit["errors"])
    sizes = list(groups.values())
    plan = routed_mapping_plan(
        layer_bytes=sizes,
        experts=experts,
        top_k=top,
        steps=steps,
        fixed_bytes=sum(fixed),
        byte_budget=budget,
    )
    checks = "".join(
        f"if(!st[{j}].call||st[{j}].size!={s.size}{'||!st[' + str(j) + '].arena' if j in scratch else ''})return -2;\n"
        for j, s in enumerate(loaded.values())
    )
    source = f"""enum {{DEPTH={depth},TOP={top},EXPERTS={experts},V={vocab},FIXED={len(fixed)},GROUPS={len(groups)}}};
#include "ck_mapped_bank.h"
int ck_generated_request(Stage *st,size_t count,int dir,int expert_dir,const int32_t *prompt,
size_t prompt_n,size_t steps,size_t limit,Stats *rows,size_t row_n,float *logits,size_t elements){{
if(!st||count!={len(names)}||!prompt||!prompt_n||prompt_n>steps||steps>{capacity}||
limit<TOP||limit>EXPERTS||!rows||row_n<steps||!logits||elements/V<steps)return -1;
{checks}
size_t resident[GROUPS]={{0}};
Bank *banks=calloc(FIXED+GROUPS*EXPERTS,sizeof(Bank));
if(!banks)return -2;
int rc=-3;
for(size_t t=0;t<steps;t++){{
Stats *r=rows+t;*r=(Stats){{0}};
struct rusage start,end;getrusage(RUSAGE_SELF,&start);
double begin=now();{_token("rows[t-1].next")}
rc=-3;if(token<0||token>=V)goto done;r->token=token;
{chr(10).join(code)}
r->elapsed=now()-begin;getrusage(RUSAGE_SELF,&end);
r->minor=end.ru_minflt-start.ru_minflt;r->major=end.ru_majflt-start.ru_majflt;
}}
rc=0;
done:
for(size_t j=0;j<FIXED+GROUPS*EXPERTS;j++)release(banks[j]);
free(banks);return rc;
}}"""
    return (
        source,
        dict(
            composition=composition,
            nodes=nodes,
            scratch=sorted(scratch),
            groups=list(groups),
            dimensions=dims,
            capacity=capacity,
            stage_order=names,
        ),
        dict(layer_bytes=sizes, **plan),
    )
