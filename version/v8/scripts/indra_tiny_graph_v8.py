"""Shape-specialize the pinned Tiny graphs into checked v8 kernel-map calls."""

import operator
from array import array
from math import prod, sqrt
from pathlib import Path

from .compile_checked_bundle_v8 import compile_checked_weight_graph
from .indra_tiny_import_v8 import Tensor, dequantize
from .ocria_generated_detector_v8 import checked_circuit

UNARY = [
    "HardSwish",
    "Softplus",
    "Sigmoid",
    "Relu",
    "Sqrt",
    "Erf",
    "Sin",
    "Cos",
    "Abs",
    "Not",
    "Trunc",
    "Bool",
]
BINARY = [
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Min",
    "Max",
    "Less",
    "Pow",
    "Xor",
    "Mod",
    "Equal",
    "And",
]
REDUCE = ["ReduceSum", "ReduceMean", "ArgMax", "Softmax", "LayerNormalization"]


def strides(shape):
    return tuple(prod(shape[i + 1 :]) for i in range(len(shape)))


def broadcast(*shapes):
    rank = max(map(len, shapes))
    out = [1] * rank
    for shape in shapes:
        for j, n in enumerate(reversed(shape), 1):
            if n != 1:
                if out[-j] not in (1, n):
                    raise ValueError(f"incompatible shapes {shapes}")
                out[-j] = n
    return tuple(out)


def const(values):
    return Tensor((len(values),), tuple(values), dtype=7)


class Plan:
    """Fold shape arithmetic and emit checked operations for one concrete feed.

    Integer activations in these bounded graphs are lengths, masks and small
    vocabulary indices. All fit exactly in FP32. Shape constants (including
    INT64_MAX slice ends) remain Python integers until consumed.
    """

    def __init__(self, inputs):
        self.ops = []
        self.weights = {}
        self.buffers = {}
        self.constants = {}
        self.inputs = {}
        for key, shape in inputs.items():
            self.inputs[key] = Tensor(
                shape,
                slot="external:" + key,
                dtype=7 if key in ("widths", "wid") else 9 if key == "mask" else 1,
            )
            self.buffers[key] = {"shape": [prod(shape)]}

    def source(self, t):
        if t.slot:
            return t.slot
        # Cache within a single specialization; the same frozen initializer
        # can be referenced by many shape-dependent operations.
        key = id(t.values)
        if key not in self.constants:
            w = f"w{len(self.weights)}"
            self.weights[w] = memoryview(array("f", t.values))
            result = self.emit("constant", [], t.shape, data_n=prod(t.shape))
            self.ops[-1]["weight_refs"] = {"data": w}
            self.constants[key] = (result.slot, t.values)
        return self.constants[key][0]

    def emit(self, k, args, shape, **dims):
        count = prod(shape)
        if not 0 < count <= 2**27 or any(i < 1 for i in shape):
            raise ValueError(f"unsupported {k} shape {shape}")
        ports = {p: self.source(t) for p, t in zip("abc", args)}
        # Preserve operation semantics in the circuit and visualizer.
        names = {"axis": REDUCE, "binary": BINARY, "unary": UNARY}
        label = names[k][dims["kind"] - 1] if k in names else k
        slot = f"v{len(self.ops)}_{label.lower()}"
        self.buffers[slot] = {"shape": [count]}
        dims.update({p + "_n": prod(t.shape) for p, t in zip("abc", args)})
        dims["output_n"] = count
        dims.update({p.upper(): n for p, n in dims.items() if p.endswith("_n")})
        self.ops.append(
            {
                "id": slot,
                "op": "tensor_" + k,
                "kernel": f"tensor_{k}_f32_checked",
                "returns_status": True,
                "graph_slots": {"inputs": ports, "outputs": {"output": slot}},
                "params": dims,
            }
        )
        return Tensor(tuple(shape), slot=slot)

    def expand(self, t, shape, steps=None, offset=0):
        if steps is None:
            if shape == t.shape:
                return t
            if broadcast(shape, t.shape) != shape:
                raise ValueError("invalid expansion")
            steps = (0,) * (len(shape) - len(t.shape)) + tuple(
                s if n > 1 else 0 for s, n in zip(strides(t.shape), t.shape)
            )
        if len(shape) > 6 or len(steps) != len(shape):
            raise ValueError("invalid affine view")
        dims = {}
        for i in range(6):
            dims[f"n{i}"] = shape[i] if i < len(shape) else 1
            dims[f"s{i}"] = steps[i] if i < len(steps) else 0
        return self.emit("expand", [t], shape, rank=len(shape), offset=offset, **dims)

    def binary(self, k, x, y):
        shape = broadcast(x.shape, y.shape)
        if (
            x.dtype == y.dtype == 7
            and x.values is not None
            and y.values is not None
            and prod(shape) == 1
        ):
            fn = {
                "Add": operator.add,
                "Sub": operator.sub,
                "Mul": operator.mul,
                "Div": operator.floordiv,
                "Mod": operator.mod,
            }.get(k)
            if fn:
                return Tensor(shape, [fn(x.values[0], y.values[0])], dtype=7)
        out = self.emit(
            "binary",
            [self.expand(t, shape) for t in (x, y)],
            shape,
            kind=BINARY.index(k) + 1,
        )
        if x.dtype == y.dtype == 7 and k in ("Add", "Mul", "Sub", "Div", "Mod"):
            if k == "Div":
                out = self.emit("unary", [out], shape, kind=11)
            out.dtype = 7
        return out

    def axis(self, k, x, axis, keep):
        s = x.shape
        i = axis % len(s)
        shape = (
            s
            if k in ("Softmax", "LayerNormalization")
            else s[:i] + ((1,) if keep else ()) + s[i + 1 :]
        )
        return self.emit(
            "axis",
            [x],
            shape,
            outer=prod(s[:i]),
            width=s[i],
            inner=prod(s[i + 1 :]),
            kind=REDUCE.index(k) + 1,
        )

    def lower(self, k, args, p):
        if k == "Constant":
            return p["value"]
        x = args[0]
        s = x.shape
        y = args[1] if len(args) > 1 else None
        if k == "DequantizeLinear":
            return dequantize(x, y, **p)
        if k == "Cast":
            dtype = p["to"]
            if x.values is not None:
                return Tensor(
                    s, x.values if dtype == 1 else list(map(int, x.values)), dtype=dtype
                )
            if dtype == 1:
                return Tensor(s, slot=x.slot)
            t = self.emit("unary", [x], s, kind={7: 11, 9: 12}[dtype])
            t.dtype = dtype
            return t
        if k == "Shape":
            return const(s)
        if k == "ConstantOfShape":
            shape = tuple(x.values)
            return self.expand(p["value"].reshape(()), shape)
        if k == "Range":
            return const(range(*(int(t.values[0]) for t in args)))
        if k == "Flatten":
            i = p["axis"]
            return x.reshape((prod(s[:i]), prod(s[i:])))
        if k == "Reshape":
            shape = tuple(d or s[i] for i, d in enumerate(y.values))
            return x.reshape(
                tuple(-prod(s) // prod(shape) if v == -1 else v for v in shape)
            )
        if k in ("Unsqueeze", "Squeeze"):
            shape = list(s)
            if k == "Unsqueeze":
                for axis in sorted(a % (len(s) + len(y.values)) for a in y.values):
                    shape.insert(axis, 1)
            else:
                for axis in sorted((a % len(s) for a in y.values), reverse=True):
                    if shape.pop(axis) != 1:
                        raise ValueError("invalid squeeze")
            return x.reshape(shape)
        if k == "Slice":
            axis = args[3].values[0] if len(args) > 3 else 0
            start, end, step = slice(
                y.values[0],
                args[2].values[0],
                args[4].values[0] if len(args) > 4 else 1,
            ).indices(s[axis])
            if step != 1:
                raise ValueError("unsupported slice")
            if x.values is not None and len(s) == 1:
                return const(x.values[start:end])
            shape = list(s)
            shape[axis] = end - start
            return self.expand(x, shape, strides(s), start * strides(s)[axis])
        if k == "Split":
            if p["axis"] != 0 or sum(y.values) != s[0]:
                raise ValueError("unsupported split")
            return tuple(
                self.expand(
                    x, (n,) + s[1:], strides(s), sum(y.values[:i]) * prod(s[1:])
                )
                for i, n in enumerate(y.values)
            )
        if k == "Gather":
            axis = p.get("axis", 0) % len(s)
            if x.values is not None and len(s) == 1 and y.values is not None:
                return Tensor(y.shape, [x.values[i] for i in y.values], dtype=x.dtype)
            shape = s[:axis] + y.shape + s[axis + 1 :]
            return self.emit(
                "pick",
                [x, y],
                shape,
                outer=prod(s[:axis]),
                width=s[axis],
                inner=prod(s[axis + 1 :]),
            )
        if k == "Concat":
            i = p["axis"] % len(s)
            if len(s) == 1 and all(t.values is not None for t in args):
                return const([v for t in args for v in t.values])
            shape = list(s)
            for t in args[1:]:
                if s[:i] + s[i + 1 :] != t.shape[:i] + t.shape[i + 1 :]:
                    raise ValueError("invalid concat")
                shape[i] += t.shape[i]
                x = self.emit("join", [x, t], shape, outer=prod(s[:i]))
            return x
        if k == "Transpose":
            perm = p["perm"]
            return self.expand(
                x, tuple(s[i] for i in perm), tuple(strides(s)[i] for i in perm)
            )
        if k == "Resize":
            n, c, h, w = s
            out = tuple(args[3].values)
            if out != (n, c, h * 2, w * 2):
                raise ValueError(f"unexpected nearest resize {s} to {out}")
            return self.expand(
                x, (n, c, h, 2, w, 2), (c * h * w, h * w, w, 0, 1, 0)
            ).reshape(out)
        if k == "DepthToSpace":
            n, c, h, w = s
            return self.expand(
                x,
                (n, c // 4, h, 2, w, 2),
                (c * h * w, 4 * h * w, w, 2 * h * w, 1, h * w),
            ).reshape((n, c // 4, h * 2, w * 2))
        if k in UNARY:
            return self.emit("unary", [x], s, kind=UNARY.index(k) + 1)
        if k in BINARY:
            return self.binary(k, x, y)
        if k == "Clip":
            if y:
                x = self.binary("Max", x, y)
            return self.binary("Min", x, args[2]) if args[2] else x
        if k == "Where":
            shape = broadcast(*(a.shape for a in args))
            return self.emit("select", [self.expand(t, shape) for t in args], shape)
        if k in ("Softmax", "ArgMax"):
            return self.axis(k, x, p["axis"], p.get("keepdims", 1))
        if k in ("ReduceMean", "ReduceSum"):
            for i in sorted((v % len(s) for v in y.values), reverse=True):
                x = self.axis(k, x, i, p["keepdims"])
            return x
        if k == "LayerNormalization":
            if abs(p["epsilon"] - 1e-5) > 1e-10:
                raise ValueError("unsupported epsilon")
            return self.binary(
                "Add", self.binary("Mul", self.axis(k, x, -1, True), y), args[2]
            )
        if k == "BatchNormalization":
            shape = (1, s[1]) + (1,) * (len(s) - 2)
            a, b, m, v = [t.reshape(shape) for t in args[1:]]
            factors = Tensor(
                shape, [w / sqrt(z + p["epsilon"]) for w, z in zip(a.values, v.values)]
            )
            return self.binary(
                "Add", self.binary("Mul", self.binary("Sub", x, m), factors), b
            )
        if k in ("MatMul", "Gemm"):
            if k == "Gemm":
                y = self.lower("Transpose", [y], {"perm": (1, 0)})
            batch = broadcast(s[:-2], y.shape[:-2])
            r, w = s[-2:]
            cols = y.shape[-1]
            if y.shape[-2] != w:
                raise ValueError("invalid matrix product")
            out = self.emit(
                "mm",
                [self.expand(t, batch + t.shape[-2:]) for t in (x, y)],
                batch + (r, cols),
                batches=prod(batch),
                rows=r,
                width=w,
                cols=cols,
            )
            return self.binary("Add", out, args[2]) if k == "Gemm" else out
        if k in ("AveragePool", "MaxPool"):
            n, c, h, w = s
            d = p["kernel_shape"][0]
            z = self.expand(
                x, (n, c, h // d, w // d, d, d), (c * h * w, h * w, w * d, d, w, 1)
            )
            return self.emit(
                "pool",
                [z],
                (n, c, h // d, w // d),
                window=d * d,
                maximum=int(k == "MaxPool"),
            )
        if k == "Conv":
            n, ic, *a = s
            oc, _, *b = y.shape
            sy, sx = ([1] + list(p["strides"]))[-2:]
            py, px = ([0] + list(p["pads"][: len(a)]))[-2:]
            ih, iw = ([1] + a)[-2:]
            kh, kw = ([1] + b)[-2:]
            oh = (ih + 2 * py - kh) // sy + 1
            ow = (iw + 2 * px - kw) // sx + 1
            if len(args) == 2:
                args.append(Tensor((oc,), [0.0] * oc))
            return self.emit(
                "conv",
                args,
                (n, oc) + (oh, ow)[-len(a) :],
                batch=n,
                ic=ic,
                ih=ih,
                iw=iw,
                oc=oc,
                kh=kh,
                kw=kw,
                sy=sy,
                sx=sx,
                py=py,
                px=px,
                groups=p["group"],
            )
        raise ValueError(k)

    def build(self, graph, outputs):
        initial, nodes = graph
        tensors = dict(initial, **self.inputs)
        for kind, ins, outs, attrs in nodes:
            args = [tensors[name] if name else None for name in ins]
            try:
                result = self.lower(kind, args, attrs)
            except Exception as exc:
                raise ValueError(f"{kind} {ins} -> {outs} failed: {exc}") from exc
            tensors.update(
                zip(
                    outs, result if isinstance(result, tuple) else [result], strict=True
                )
            )
        self.outputs = {name: tensors[name] for name in outputs}

    def compile(self, folder, name):
        graph = checked_circuit(name, self.buffers, self.ops)
        keep = list(self.inputs) + [t.slot for t in self.outputs.values()]
        fn, arena, view, _lib = compile_checked_weight_graph(
            Path(folder),
            graph,
            self.weights,
            {k: ([len(v)], "F32") for k, v in self.weights.items()},
            preserve_activations=keep,
        )

        def execute(feed):
            for key, t in self.inputs.items():
                view(key).reshape(t.shape)[:] = feed[key]
            if fn(arena, len(arena)):
                raise ValueError(f"{name} kernel failed")
            return {
                key: view(t.slot).reshape(t.shape).copy()
                for key, t in self.outputs.items()
            }

        return execute
