"""Schedule a packet over the already checked single-position target call IR."""
import json


def emit_verify(folder, capacity):
    ir = json.loads((folder/"call.json").read_text())
    bindings = json.loads((folder/"execution-bindings.json").read_text())
    ports = bindings["ports"]
    ops = ir["operations"]
    buffers = {b["name"]: b for b in ir["memory"]["activations"]["buffers"]}
    # Keep sequence banks and read-only inputs (e.g. expert slot tables) in
    # the original arena. Private row storage is contiguous per activation.
    private = {ports["anchor"]["buffer"]}
    for op in ops:
        for arg in op["args"]:
            if arg["source"].startswith(("output:", "scratch:")):
                ref = arg["buffer_ref"]
                if buffers[ref]["lifetime"] == "call":
                    private.add(ref)
    offsets = {}
    stride = 0
    for key in sorted(private):
        stride = (stride + 63) & ~63
        offsets[key] = stride
        stride += buffers[key]["size"]
    stride = (stride + 63) & ~63

    def address(key, row):
        return f"(workspace + {offsets[key]}ul * rows + {buffers[key]['size']}ul * {row})"

    anchor, candidate, feedback = (address(ports[key]["buffer"], "row")
                                   for key in ("anchor", "candidate", "feedback"))
    lines = ['#include "ckernel_transformer_rows_checked.h"', '#include "target/generated.c"', '#include <stdlib.h>', '#include <string.h>', f"""
#ifdef CK_PACKET_OPS
_Static_assert(CK_PACKET_OPS == {len(ops)}, "unexpected packet op count");
extern uint64_t *ck_packet_times;
extern uint64_t ck_packet_now(void);
#define PACKET_BEGIN() do {{ if (ck_packet_times) start = ck_packet_now(); }} while (0)
#define PACKET_END(i) do {{ if (ck_packet_times) ck_packet_times[i] += ck_packet_now() - start; }} while (0)
#else
#define PACKET_BEGIN() ((void)0)
#define PACKET_END(i) ((void)0)
#endif
int ck_verify_packet(uint8_t *arena, size_t bytes, size_t position, int32_t anchor,
                     const int32_t *packet, size_t rows, int32_t *ids, float *states) {{
    if (!arena || (uintptr_t)arena % 64 || bytes < {bindings['arena_bytes']}ul ||
        !rows || position >= {capacity}u || rows > {capacity}u - position ||
        rows > SIZE_MAX / {stride}ul || !packet || !ids || !states) return -1;
    uint8_t *workspace = aligned_alloc(64, rows * {stride}ul);
    if (!workspace) return -1;
    CKCheckedArenaModel storage = {{arena}}, *model = &storage;
    int status = 0;
#ifdef CK_PACKET_OPS
    uint64_t start = 0;
#endif
    for (size_t row = 0; row < rows; ++row)
        memcpy({anchor}, row ? packet + row - 1 : &anchor, sizeof(anchor));
"""]
    for index, op in enumerate(ops):
        # Only providers with the contiguous, ordered row contract can
        # coalesce projections. Attention appends must run in causal order.
        multi = op["function"] in ("linear_rows_checked_f32", "linear_rows_q8_0_checked_f32",
                                   "linear_rows_q8_0_checked_q8_activation")
        routed = op["function"] in ("routed_swiglu_experts_checked_q4_k_q8_0",
                                   "routed_swiglu_experts_checked_q4_k_q8_0_q8_activation")
        extents = {"hidden": "hidden_elements", "ids": "id_elements",
                   "route_weights": "route_elements", "expert_output": "expert_output_elements",
                   "output": "output_capacity", "work": "work_elements"} if routed else {}
        constants = {arg["name"]: arg["expr"] for arg in op["args"]}
        args = []
        for arg in op["args"]:
            expr, key = arg["expr"], arg.get("buffer_ref")
            if routed and arg["name"] in extents:
                if key not in private:
                    raise ValueError("expected packet-private routed buffer")
                needed = 4 * int(constants[extents[arg["name"]]])
                size = buffers[key]["size"]
                if size < needed or (arg["name"] != "work" and size != needed):
                    raise ValueError("invalid routed packet row extent")
            if key in private:
                original = f"(model->bump + {buffers[key]['define']})"
                if not expr.endswith(original):
                    raise ValueError("unsupported activation view for " + key)
                if multi and arg["source"] == "scratch:activation":
                    needed = int(next(a["expr"] for a in op["args"] if a["name"] == "activation_bytes"))
                    if buffers[key]["size"] < needed:
                        raise ValueError("undersized packed activation workspace")
                elif multi and buffers[key]["size"] != 4 * int(next(
                        a["expr"] for a in op["args"] if a["name"] == arg["name"] + "_elements")):
                    raise ValueError("projection buffer must be one contiguous row")
                expr = expr[:-len(original)] + address(key, "0" if multi else "row")
            elif routed and (arg["name"] == "rows" or arg["name"] in extents.values()):
                if arg["name"] == "rows" and expr != "1":
                    raise ValueError("expected one routed row")
                expr = f"{int(expr)}ul * chunk"
            elif expr == "position":
                expr = "position + row"
            elif multi and arg["name"] in ("rows", "input_elements", "output_elements", "activation_bytes"):
                if arg["name"] == "rows" and expr != "1":
                    raise ValueError("expected one projection row")
                expr = f"{int(expr)}ul * rows"
            args.append(expr)
        lines.append("    PACKET_BEGIN();")
        if routed:
            lines.append("    for (size_t row = 0; row < rows; row += CHECKED_ROUTED_EXPERT_MAX_ROWS) {")
            lines.append("        size_t chunk = rows - row;")
            lines.append("        if (chunk > CHECKED_ROUTED_EXPERT_MAX_ROWS) chunk = CHECKED_ROUTED_EXPERT_MAX_ROWS;")
        elif not multi:
            lines.append("    for (size_t row = 0; row < rows; ++row) {")
        indent = "    " if multi else "        "
        lines.append(f"{indent}status = {op['function']}({', '.join(args)});")
        lines.append(indent + "if (status) goto done;")
        if not multi:
            lines.append("    }")
        lines.append(f"    PACKET_END({index});")
    lines.append(f"""
    for (size_t row = 0; row < rows; ++row) {{
        memcpy(ids + row, {candidate}, sizeof(*ids));
        memcpy(states + row * {ports['feedback']['elements']}u, {feedback}, {ports['feedback']['bytes']}u);
    }}
done:
    free(workspace);
    return status;
}}
""")
    (folder.parent/"verify.c").write_text("\n".join(lines))
    return len(ops)
