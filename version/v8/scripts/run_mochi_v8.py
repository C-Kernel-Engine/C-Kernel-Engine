"""Bind prepared Mochi tensors to an ordinary checked native entry."""

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


class Entry:
    def __init__(self, folder, circuit, checkpoint, shared):
        self.circuit = circuit
        folder.mkdir()

        def load(name):
            shape, dtype = circuit.weights[name]
            yield checkpoint.tensor(name, shape) if dtype == "F32" else checkpoint.tensor(name, shape, dtype)

        fresh = shared.layout is None
        self.run, self.arena, self.view, self.library = compile_checked_weight_graph(
            folder,
            circuit.graph,
            None if fresh else shared.weights,
            circuit.weights,
            source_config=circuit.config(),
            shared_arena=shared,
            weight_loader=load if fresh else None,
            preserve_activations=[circuit.output]
            + ([circuit.velocity] if hasattr(circuit, "velocity") else []),
        )
        print(
            folder.name,
            len(circuit.ops),
            "calls",
            len(self.arena),
            "arena bytes",
            flush=True,
        )

    def __call__(self, **inputs):
        expected = {
            name[9:] for name in self.circuit.sizes if name.startswith("external:")
        }
        if set(inputs) != expected:
            raise ValueError("external input mismatch")
        for name, value in inputs.items():
            dtype = "int32" if name in self.circuit.int_inputs else "float32"
            arr = value.ravel()
            if arr.dtype != dtype:
                raise ValueError("wrong dtype for " + name)
            dest = self.view(name, dtype).reshape(-1)
            if arr.size != dest.size:
                raise ValueError("wrong length for " + name)
            dest[:] = arr
        status = self.run(self.arena, len(self.arena))
        if status:
            raise RuntimeError(
                f"generated {self.circuit.graph['name']} returned {status}"
            )
        return self.view(self.circuit.output).flatten()
