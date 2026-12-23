"""Interleave generated projection replays and optional PyTorch CPU references."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_v8_audio_source_projection_generated import GeneratedSourceProjectionTest


def benchmark(calls, rounds, iterations):
    samples = {name: [] for name in calls}
    order = random.Random(117)
    for call in calls.values():
        for _ in range(40):
            call()
    for _ in range(rounds):
        for name in order.sample(list(calls), len(calls)):
            call = calls[name]
            start = time.perf_counter_ns()
            for _ in range(iterations):
                call()
            samples[name].append((time.perf_counter_ns() - start) / (1000 * iterations))
    return {key: {'median_us': float(np.median(values)), 'samples_us': values}
            for key, values in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-isa', default='portable',
                        choices=['portable', 'avx2_fma', 'avx512_vnni'])
    parser.add_argument('--torch', action='store_true', help='also run PyTorch 2.8 CPU')
    parser.add_argument('--rounds', type=int, default=31)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if min(args.rounds, args.iterations) < 1:
        parser.error('positive rounds and iterations required')

    replay = GeneratedSourceProjectionTest()
    calls, outputs, builds = {}, {}, {}
    result = {'target': args.target_isa, 'platform': platform.platform(),
              'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              'iterations': args.iterations, 'builds': builds}

    def capture(name):
        def register(execute, x, w, b, output, root):
            calls[name] = execute
            outputs[name] = output
            builds[name] = json.loads((root / 'build-identity.json').read_text())
            digest = hashlib.sha256(x.tobytes() + w.tobytes() + b.tobytes()).hexdigest()
            if result.setdefault('input_sha256', digest) != digest:
                raise ValueError('inputs changed across builds')
            if name == 'system':
                inputs.extend((x.copy(), w.copy(), b.copy()))
        return register

    inputs = []
    for name in ('system', 'poly9'):
        replay.check_projection(poly9=name == 'poly9', projection_only=True,
                                target_isa=args.target_isa, measure=capture(name))
    with tempfile.TemporaryDirectory() as temp:
        if args.torch:
            import torch
            torch.set_num_threads(1)
            result['torch_version'] = torch.__version__
            result['torch_cpu'] = torch.backends.cpu.get_cpu_capability()
            x, w, b = map(torch.from_numpy, inputs)

            class Projection(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer('weight', w)
                    self.register_buffer('bias', b)

                def forward(self, value):
                    return torch.tanh(torch.nn.functional.linear(value, self.weight, self.bias))

            model = Projection().eval()
            exported = torch.export.export(model, (x,))
            path = torch._inductor.aoti_compile_and_package(
                exported, package_path=str(Path(temp).resolve() / 'projection.pt2'))
            with torch.no_grad():
                for name, fn in [('eager', model), ('compile', torch.compile(model, fullgraph=True)),
                                 ('aot', torch._inductor.aoti_load_package(path))]:
                    outputs[name] = fn(x).numpy().reshape(-1).copy()
                    calls[name] = lambda fn=fn: fn(x)
                result['time'] = benchmark(calls, args.rounds, args.iterations)
        else:
            result['time'] = benchmark(calls, args.rounds, args.iterations)
    result['max_abs_vs_system'] = {}
    for name, values in outputs.items():
        np.testing.assert_allclose(values, outputs['system'], rtol=0, atol=2e-7, equal_nan=False)
        result['max_abs_vs_system'][name] = float(np.max(np.abs(values - outputs['system'])))
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    for name, entry in result['time'].items():
        print(f"{name:10s} {entry['median_us']:9.2f} us")


if __name__ == '__main__':
    main()
