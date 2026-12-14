"""Observe the generated FP32 training schedule alongside the certification oracle."""

from array import array
from collections import defaultdict
import ctypes as C

import math

Observer = C.CFUNCTYPE(None, C.c_int, C.c_int, C.c_void_p, C.c_size_t)


class ActivationTrace:
    def __init__(self, ir, layout):
        self.slots = {t["id"]: t for t in layout["tensors"]}
        self.size = layout["total_bytes"]
        self.forward = {}
        self.gradients = {}
        self.errors = []
        self.rows = {}
        self.produced = defaultdict(list)
        self.reads = defaultdict(list)
        self.writers = {}
        self.callback = Observer(self.observe)
        self.order = {op["op_id"]: i for i, op in enumerate(ir["forward"])}
        self.reverse = {op["op_id"]: i for i, op in enumerate(ir["backward"])}
        for op in ir["forward"]:
            if op.get("phase") == "bridge":
                continue
            for ref in op["dataflow"]["outputs"].values():
                self.add(ref["tensor"], op["op_id"], op.get("kernel_id"))
        kernels = {op["op_id"]: op.get("kernel_id") for op in ir["forward"]}
        for saved in layout["activation_lifetimes"]["tensors"]:
            tid = saved["tensor"]
            self.add(tid, saved["producer"], kernels[saved["producer"]])
            for read in saved["consumers"]:
                item = dict(read, intact=None)
                self.rows[tid]["consumers"].append(item)
                self.reads[read["op_id"]].append((tid, item))
        for index, op in enumerate(ir["backward"]):
            for ref in op["dataflow"]["outputs"].values():
                grad = ref["tensor"]
                if grad.startswith("grad.act.") and grad[9:] in self.rows:
                    self.writers[grad[9:]] = (index, op["op_id"], op["kernel_id"])

    def add(self, tid, op_id, kernel):
        if tid in self.rows:
            return
        slot = self.slots[tid]
        if slot["dtype"] != "fp32":
            raise ValueError(f"expected FP32 activation {tid}")
        self.rows[tid] = dict(
            tensor=tid,
            producer=op_id,
            kernel=kernel,
            offset=slot["offset"],
            bytes=slot["bytes"],
            consumers=[],
        )
        self.produced[op_id].append(tid)

    def observe(self, phase, op_id, addr, floats):
        # Exceptions cannot propagate through ctypes callbacks.
        try:
            if not addr or floats * 4 != self.size:
                raise ValueError("activation arena size mismatch")

            def copy(tid):
                slot = self.slots[tid]
                off, size = slot["offset"], slot["bytes"]
                if (
                    off < 0
                    or size <= 0
                    or off + size > self.size
                    or slot["dtype"] != "fp32"
                ):
                    raise ValueError(f"invalid activation slot {tid}")
                return array("f", C.string_at(addr + off, size))

            if phase == 0:
                for tid in self.produced[op_id]:
                    self.forward[tid] = copy(tid)
            elif phase == 1:
                for tid, read in self.reads[op_id]:
                    read["intact"] = self.forward[tid].tobytes() == copy(tid).tobytes()
            elif phase == 2:
                for tid in self.writers:
                    self.gradients[tid] = copy("grad.act." + tid)
        except Exception as exc:
            self.errors.append(str(exc))

    def report(self, reference, compare, args):
        failures = []
        counts = {"forward": 0, "gradients": 0, "reads": 0}

        def check(phase, tid, values, atol, rtol):
            expected = reference[phase].get(tid)
            if expected is None:
                failures.append(
                    dict(phase=phase, tensor=tid, reason="missing PyTorch slot")
                )
                return {"passed": False, "reason": "missing PyTorch slot"}
            result = compare(values, expected, atol, rtol)
            counts[phase] += 1
            if not result["passed"]:
                failures.append(dict(phase=phase, tensor=tid))
            return result

        for tid, row in self.rows.items():
            if tid not in self.forward:
                failures.append(
                    dict(phase="forward", tensor=tid, reason="missing producer event")
                )
                row["forward"] = {"passed": False}
            else:
                row["forward"] = check(
                    "forward",
                    tid,
                    self.forward[tid],
                    args.logits_abs_tol,
                    args.logits_rel_tol,
                )
        for op_id, reads in self.reads.items():
            for tid, read in reads:
                counts["reads"] += int(read["intact"] is not None)
                if not read["intact"]:
                    failures.append(
                        dict(
                            phase="retention",
                            tensor=tid,
                            op_id=op_id,
                            reason=(
                                "changed" if read["intact"] is False else "missing read"
                            ),
                        )
                    )
        for tid, (index, op_id, kernel) in sorted(
            self.writers.items(), key=lambda x: x[1][0]
        ):
            if tid not in self.gradients:
                failures.append(
                    dict(
                        phase="gradients", tensor=tid, reason="missing reverse snapshot"
                    )
                )
                continue
            values = self.gradients[tid]
            result = check(
                "gradients", tid, values, args.gradient_abs_tol, args.gradient_rel_tol
            )
            result.update(
                op_id=op_id,
                kernel=kernel,
                norm=(
                    math.sqrt(math.fsum(v * v for v in values))
                    if all(map(math.isfinite, values))
                    else None
                ),
            )
            self.rows[tid]["gradient"] = result

        def event_order(failure):
            tid = failure["tensor"]
            if failure["phase"] == "forward":
                return (0, self.order[self.rows[tid]["producer"]], 0)
            if failure["phase"] == "retention":
                return (1, self.reverse[failure["op_id"]], 0)
            return (1, self.writers[tid][0], 1)

        failures.sort(key=event_order)
        for failure in failures:
            row = self.rows[failure["tensor"]]
            failure.setdefault(
                "op_id",
                (
                    self.writers[row["tensor"]][1]
                    if failure["phase"] == "gradients"
                    else row["producer"]
                ),
            )
        return dict(
            passed=bool(all(counts.values()) and not failures and not self.errors),
            counts=counts,
            first_divergence=failures[0] if failures else None,
            failures=failures,
            errors=self.errors,
            tensors=list(self.rows.values()),
        )
