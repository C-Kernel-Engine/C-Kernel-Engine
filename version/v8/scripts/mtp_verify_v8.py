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
    lines = ['#include "target/generated.c"', '#include <stdlib.h>', '#include <string.h>', f"""
int ck_verify_packet(uint8_t *arena, size_t bytes, size_t position, int32_t anchor,
                     const int32_t *packet, size_t rows, int32_t *ids, float *states) {{
    if (!arena || (uintptr_t)arena % 64 || bytes < {bindings['arena_bytes']}ul ||
        !rows || position >= {capacity}u || rows > {capacity}u - position ||
        rows > SIZE_MAX / {stride}ul || !packet || !ids || !states) return -1;
    uint8_t *workspace = aligned_alloc(64, rows * {stride}ul);
    if (!workspace) return -1;
    CKCheckedArenaModel storage = {{arena}}, *model = &storage;
    int status = 0;
    for (size_t row = 0; row < rows; ++row)
        memcpy({anchor}, row ? packet + row - 1 : &anchor, sizeof(anchor));
"""]
    for op in ops:
        # Only providers with the contiguous, ordered row contract can
        # coalesce projections. Attention appends must run in causal order.
        multi = op["function"] in ("linear_rows_checked_f32", "linear_rows_q8_0_checked_f32",
                                   "linear_rows_q8_0_checked_q8_activation")
        args = []
        for arg in op["args"]:
            expr, key = arg["expr"], arg.get("buffer_ref")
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
            elif expr == "position":
                expr = "position + row"
            elif multi and arg["name"] in ("rows", "input_elements", "output_elements", "activation_bytes"):
                if arg["name"] == "rows" and expr != "1":
                    raise ValueError("expected one projection row")
                expr = f"{int(expr)}ul * rows"
            args.append(expr)
        if not multi:
            lines.append("    for (size_t row = 0; row < rows; ++row) {")
        indent = "    " if multi else "        "
        lines.append(f"{indent}status = {op['function']}({', '.join(args)});")
        lines.append(indent + "if (status) goto done;")
        if not multi:
            lines.append("    }")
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
