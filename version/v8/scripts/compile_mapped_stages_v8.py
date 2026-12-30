"""Build mapped stage declarations using the checked graph compiler."""

import argparse
import json
from pathlib import Path
from version.v8.scripts import mapped_graph_v8 as declarations
from version.v8.scripts.mapped_graph_v8 import stored_bytes, PACKED


class Stage(declarations.Stage):
    def compile(self, root):
        from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph

        folder = root / self.name
        folder.mkdir(parents=True, exist_ok=True)
        graph = self.g.finish().circuit
        path = folder / "circuit.json"
        path.write_text(json.dumps(graph))
        entries = []
        offset = 4096
        for name, (shape, dtype) in self.g.weights.items():
            size = stored_bytes(shape, dtype)
            offset = (offset + 63) & ~63
            entries.append(
                dict(name=name, shape=shape, dtype=dtype, size=size, file_offset=offset)
            )
            offset += size
        config = dict(
            model=graph["name"],
            arch=graph["name"],
            activation_buffer_dtypes=self.types,
            numerical_contract_mode="production",
            num_layers=1,
            embed_dim=self.geom["width"],
            num_heads=self.geom["heads"],
            num_kv_heads=self.geom["heads"],
            head_dim=self.geom["head_dim"],
            intermediate_size=self.geom["inner"],
            context_length=1,
            max_seq_len=1,
            vocab_size=self.geom["vocab"],
        )
        source = dict(template=graph, entries=entries, config=config, quant_summary={})
        layout, plan, *_ = compile_native_graph(folder, source, path)
        print(
            self.name,
            len(plan["operations"]),
            layout["memory"]["arena"]["total_size"],
            flush=True,
        )


def stages(spec, capacity, packed=None, mixed=False):
    return declarations.stages(spec, capacity, packed, mixed, factory=Stage)


def build(spec):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--stage", action="append")
    parser.add_argument(
        "--packed",
        choices=[fmt for fmt in PACKED if fmt.startswith("iq")],
        help="routed expert projections only",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Q4_K FP8 attention and non-routed FFN projections, Q6_K vocabulary head",
    )
    args = parser.parse_args()
    if not 1 <= args.capacity <= 32768:
        parser.error("capacity must be between 1 and 32768")
    graphs = list(stages(spec, args.capacity, args.packed, args.mixed))
    if args.stage and set(args.stage) - {g.name for g in graphs}:
        parser.error("unknown stage")
    for stage in graphs:
        if not args.stage or stage.name in args.stage:
            stage.compile(args.root)
