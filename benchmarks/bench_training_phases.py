"""Single-core CPU training primitives. AdamW includes the PyTorch optimizer API."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import torch

import runtime_ledger as ledger


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    torch.use_deterministic_algorithms(True)
    lib = ct.CDLL(str(args.library.resolve()))
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    forward, backward, adam = lib.rmsnorm_forward, lib.rmsnorm_backward, lib.adamw_update_f32
    forward.argtypes = [p]*4 + [i]*3 + [f]
    backward.argtypes = [p]*6 + [i]*3
    adam.argtypes = [p]*4 + [ct.c_size_t] + [f]*5 + [i]
    for fn in (forward, backward, adam):
        fn.restype = None
    rows, width = args.rows, args.width
    x = torch.randn(rows, width, requires_grad=True)
    w = torch.randn(width, requires_grad=True)
    dy = torch.randn_like(x)
    y, dx, dw, cache = torch.empty_like(x), torch.empty_like(x), torch.empty_like(w), torch.empty(rows)
    norm = lambda: torch.nn.functional.rms_norm(x, (width,), w, eps=1e-5)
    ref = norm()
    ptr = lambda *tensors: tuple(t.data_ptr() for t in tensors)
    fp = ptr(x, w, y, cache) + (rows, width, width, 1e-5)
    bp = ptr(dy, x, w, cache, dx, dw) + (rows, width, width)
    start = x.detach().clone()
    weight, param = start.clone(), torch.nn.Parameter(start.clone())
    m, v = torch.zeros_like(x), torch.zeros_like(x)
    opt = torch.optim.AdamW([param], lr=0.001, weight_decay=0.01, foreach=False, fused=False)
    param.grad = dy
    ap = ptr(dy, weight, m, v) + (x.numel(), .001, .9, .999, 1e-8, .01)
    context = dict(ledger.host(), seed=73, rows=rows, width=width, workers=1,
                   torch=str(torch.__version__), library=ledger.fingerprint(args.library))
    ok = True
    for phase in ('rmsnorm_forward', 'rmsnorm_backward', 'adamw'):
        times = {'cke': [], 'torch': []}
        errors = []
        verified = True
        for step in range(1, 14):
            if phase == 'rmsnorm_forward':
                calls = dict(cke=lambda: forward(*fp), torch=norm)
            elif phase == 'rmsnorm_backward':
                calls = dict(cke=lambda: backward(*bp),
                             torch=lambda: torch.autograd.grad(ref, (x, w), dy, retain_graph=True))
            else:
                calls = dict(cke=lambda: adam(*ap, step), torch=opt.step)
            outputs = {}
            for engine in list(calls)[::1 if step % 2 else -1]:
                t = time.perf_counter_ns()
                outputs[engine] = calls[engine]()
                elapsed = time.perf_counter_ns() - t
                if step > 1:
                    times[engine].append(elapsed * 1e-9)
            if phase == 'rmsnorm_forward':
                pairs = [(y, outputs['torch'])]
            elif phase == 'rmsnorm_backward':
                pairs = list(zip((dx, dw), outputs['torch']))
            else:
                state = opt.state[param]
                pairs = [(weight, param), (m, state['exp_avg']), (v, state['exp_avg_sq'])]
            with torch.no_grad():
                errors.append(max(float((a-b).abs().max()) for a, b in pairs))
                verified &= all(torch.allclose(a, b, atol=2e-5, rtol=1e-4) for a, b in pairs)
        key = ledger.save('training_primitives', phase, context, times, dict(errors=errors),
                          verified=verified, path=args.database)
        print(json.dumps(dict(id=key, phase=phase, verified=verified, max_error=max(errors))))
        ok &= verified
    return ok


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('--rows', type=int, default=128)
    parser.add_argument('--width', type=int, default=5120)
    args = parser.parse_args()
    if min(args.rows, args.width) < 1 or args.rows * args.width > 2**31-1:
        parser.error('invalid training geometry')
    raise SystemExit(0 if run(args) else 1)
