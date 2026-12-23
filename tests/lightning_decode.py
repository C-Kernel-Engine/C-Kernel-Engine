"""Single-session incremental Lightning target and MTP execution through generated C."""

import re
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import (
    SharedWeightArena,
    compile_checked_weight_graph,
)
from version.v8.scripts.lightning_mtp_v8 import build_mtp, build_target
from version.v8.scripts.strict_json_v8 import load_unique_json


def _read_tensor(handle, name, stored, dtype):
    # Register bfloat16 with NumPy before asking safetensors to expose it.
    from ml_dtypes import bfloat16

    raw = handle.get_tensor(name)
    if raw.dtype != (bfloat16 if stored == "BF16" else np.float32):
        raise ValueError(f"unexpected Lightning tensor storage for {name}")
    if dtype == "BF16" and stored == "BF16":
        return raw.view(np.uint16)
    if dtype == "F32":
        return raw.astype(np.float32, copy=False)
    raise ValueError(f"unsupported Lightning conversion for {name}")


@contextmanager
def checkpoint_loader(root, c, schema):
    """Read BF16 weights in declaration order, with one expert at a time resident."""
    from safetensors import safe_open

    root = Path(root).resolve()
    index = load_unique_json(root / "model.safetensors.index.json")["weight_map"]
    with ExitStack() as stack:
        handles = {}

        def tensor(name, shape, dtype):
            shard = index.get(name)
            if (
                not isinstance(shard, str)
                or not shard.endswith(".safetensors")
                or Path(shard).name != shard
            ):
                raise ValueError(f"missing or invalid Lightning shard for {name}")
            if shard not in handles:
                print(f"Opening Lightning shard {len(handles)+1}: {shard}", file=sys.stderr, flush=True)
                handles[shard] = stack.enter_context(safe_open(root / shard, framework="np", device="cpu"))
            f = handles[shard]
            meta = f.get_slice(name)
            stored = "F32" if name.endswith("e_score_correction_bias") else "BF16"
            if meta.get_shape() != list(shape) or meta.get_dtype() != stored:
                raise ValueError(f"invalid Lightning tensor {name}")
            return _read_tensor(f, name, stored, dtype)

        def load(name):
            shape, dtype = schema[name]
            match = re.fullmatch(r"(?:l([0-9]+)__)?expert_(up|down)", name)
            if match:
                layer, role = match.groups()
                base = f"backbone.layers.{layer}" if layer is not None else "mtp.layers.1"
                for j in range(shape[0]):
                    yield tensor(f"{base}.mixer.experts.{j}.{role}_proj.weight", shape[1:], dtype)[None]
            elif name.endswith(".mixer.params"):
                prefix = name.removesuffix("params")
                heads = c["mamba_num_heads"]
                inner = heads * c["mamba_head_dim"]
                conv = inner + 2 * c["n_groups"] * c["ssm_state_size"]
                for key, dims in (
                    ("conv1d.weight", (conv, 1, c["conv_kernel"])),
                    ("conv1d.bias", (conv,)),
                    ("dt_bias", (heads,)),
                    ("A_log", (heads,)),
                    ("D", (heads,)),
                    ("norm.weight", (inner,)),
                ):
                    values = tensor(prefix + key, dims, "F32").reshape(-1)
                    yield -np.exp(values) if key == "A_log" else values
            else:
                yield tensor(name, shape, dtype)

        yield load


class Decoder:
    """Fixed-capacity token entry. A failed native call invalidates this session until reset."""

    def __init__(
        self,
        folder,
        c,
        capacity,
        *,
        draft=False,
        verifier=False,
        checkpoint=None,
        weights=None,
        loader=None,
    ):
        if sum(x is not None for x in (checkpoint, weights, loader)) != 1:
            raise ValueError("supply one weight source")
        graph, cfg, schema = build_mtp(c, 1, capacity=capacity) if draft else build_target(c, capacity)
        folder.mkdir(parents=True, exist_ok=False)
        if verifier and (draft or capacity < 2):
            raise ValueError("pair verification needs a target with two free rows")
        self._uses_position = any(p["name"] == "position" for p in graph["native_entry"]["params"])
        self._pair = None
        with ExitStack() as stack:
            shared = SharedWeightArena(directory=folder) if verifier or draft else None
            if shared:
                stack.enter_context(shared.backing)
            if checkpoint is not None:
                loader = stack.enter_context(checkpoint_loader(checkpoint, c, schema))
            self.run, self.arena, self.view, self.lib = compile_checked_weight_graph(
                folder,
                graph,
                weights,
                schema,
                source_config=cfg,
                weight_loader=loader,
                file_backed=shared is None,
                shared_arena=shared,
            )
            if draft:
                # Only the attention cache influences later MTP rows. For a known token,
                # stop here instead of evaluating experts and the vocabulary projection.
                ops = graph["block_types"]["block"]["body"]["ops"]
                boundary = next(i for i, node in enumerate(ops) if node["id"] == "context")
                del ops[boundary + 1 :]
                # The cache-only prefix ends before routing and readout.
                active = {op["op"] for op in ops}
                graph["required_numerical_contracts"] = {
                    key: rule for key, rule in graph["required_numerical_contracts"].items()
                    if active.intersection(rule["template_ops"])
                }
                sync = folder / "sync"
                sync.mkdir()
                names = {key for op in ops for key in op.get("weight_refs", {}).values()}
                subset = {key: spec for key, spec in schema.items() if key in names}
                self._sync = compile_checked_weight_graph(
                    sync,
                    graph,
                    {key: shared.weights[key] for key in subset},
                    subset,
                    source_config=cfg,
                    file_backed=True,
                )
            if verifier:
                verify_graph, verify_cfg, verify_schema = build_target(c, capacity, verify=True)
                pair = folder / "verify"
                pair.mkdir()
                self._pair = compile_checked_weight_graph(
                    pair,
                    verify_graph,
                    shared.weights,
                    verify_schema,
                    source_config=verify_cfg,
                    shared_arena=shared,
                )
                verify_view = self._pair[2]
                self._branches = []
                self._kv = []
                for name in graph["activation_buffers"]:
                    if name.endswith("__mamba_state"):
                        self._branches.append((self.view(name), verify_view(name).reshape(2, -1)))
                    if name.endswith(("__cache_k", "__cache_v")):
                        self._kv.append((self.view(name), verify_view(name)))
        self.capacity = capacity
        self.width = c["hidden_size"]
        self.vocab = c["vocab_size"]
        self.draft = draft
        self.cache_names = [
            key
            for key in graph["activation_buffers"]
            if key.endswith(("cache_k", "cache_v", "__mamba_state"))
        ]
        self._states = [
            self.view(name) for name in graph["activation_buffers"] if name.endswith("__mamba_state")
        ]
        self._pending = None
        self.reset()

    def reset(self):
        if self._pending is not None:
            raise RuntimeError("pending decode transaction")
        for state in self._states:
            state.fill(0)
        # KV is append-only. At position i the kernel only reads [0,i).
        self.position = 0
        self.failed = False

    def _check(self, token, hidden):
        if self.failed or self.position >= self.capacity:
            raise RuntimeError("invalid session or context exhausted")
        if type(token) is not int or not 0 <= token < self.vocab:
            raise ValueError("invalid token")
        if self.draft:
            if (
                not isinstance(hidden, np.ndarray)
                or hidden.shape != (self.width,)
                or hidden.dtype != np.float32
                or not np.isfinite(hidden).all()
            ):
                raise ValueError("expected a finite target hidden row")
        elif hidden is not None:
            raise ValueError("target consumes token IDs only")

    def sync(self, token, hidden):
        """Advance the draft through a known token without producing logits."""
        if not self.draft:
            raise RuntimeError("only the draft has a sync entry")
        self._check(token, hidden)
        run, arena, view, _ = self._sync
        view("hidden")[0] = hidden
        view("draft_ids", np.int32)[0] = token
        i = self.position
        # Lightning has one unrotated MTP attention layer. Its new K/V depend
        # only on this row. Stage at zero, discard attention output and append
        # the keys and values at the real position without reading old KV.
        code = run(arena, len(arena), 0)
        if code:
            raise RuntimeError(f"generated draft sync failed at {i}: {code}")
        for key in ("cache_k", "cache_v"):
            self.view(key)[:, i] = view(key)[:, 0]
        self.position += 1

    def step(self, token, hidden=None):
        self._check(token, hidden)
        if self.draft:
            self.view("hidden")[0] = hidden
        self.view("draft_ids", np.int32)[0] = token
        args = (self.position,) if self._uses_position else ()
        code = self.run(self.arena, len(self.arena), *args)
        if code:
            self.failed = True
            raise RuntimeError(f"generated decode failed at {self.position}: {code}")
        self.position += 1
        return int(self.view("proposal", np.int32)[0]), self.view("draft_hidden")[0].copy()

    def verify_pair(self, anchor, candidate):
        """Consume the authoritative anchor and optionally commit one matching candidate.

        Returns the greedy token after the anchor, its hidden row, and (only on
        acceptance) the bonus prediction and hidden row after the candidate.
        """
        if self._pair is None or self.failed or self.position + 2 > self.capacity:
            raise RuntimeError("pair verification unavailable")
        if any(type(token) is not int or not 0 <= token < self.vocab for token in (anchor, candidate)):
            raise ValueError("invalid pair")
        run, arena, view, _ = self._pair
        start = self.position
        for state, branch in self._branches:
            branch[0] = state
        for cache, branch in self._kv:
            branch[:, :start] = cache[:, :start]
        view("draft_ids", np.int32)[:] = [anchor, candidate]
        args = (start,) if self._uses_position else ()
        code = run(arena, len(arena), *args)
        if code:
            raise RuntimeError(f"generated verifier failed at {start}: {code}")
        truth = int(view("verified", np.int32)[0])
        accepted = truth == candidate
        stop = start + 1 + int(accepted)
        hidden = view("draft_hidden")
        bonus = (int(view("proposal", np.int32)[0]), hidden[1].copy()) if accepted else None
        # No live cache or scan state is modified until both rows have succeeded.
        self.failed = True
        for state, branch in self._branches:
            state[:] = branch[int(accepted)]
        for cache, branch in self._kv:
            cache[:, start:stop] = branch[:, start:stop]
        self.position = stop
        self.failed = False
        return truth, hidden[0].copy(), bonus

    @contextmanager
    def transaction(self):
        """Restore convolution, SSM and the logical KV length on rejection or exception."""
        if self.failed or self._pending is not None:
            raise RuntimeError("invalid or nested decode transaction")
        position = self.position
        snapshots = [s.copy() for s in self._states]
        committed = False

        def commit():
            nonlocal committed
            if self._pending is not commit or self.failed or committed:
                raise RuntimeError("invalid decode commit")
            committed = True

        self._pending = commit
        try:
            yield commit
        except BaseException:
            committed = False
            raise
        finally:
            if not committed or self.failed:
                for state, saved in zip(self._states, snapshots):
                    state[:] = saved
                self.position = position
                self.failed = False
            self._pending = None


def load_weights(directory, declarations):
    """Load only MTP, embedding and head tensors from an indexed Lightning checkpoint."""
    from pathlib import Path

    import numpy as np
    from safetensors import safe_open

    from version.v8.scripts.strict_json_v8 import load_unique_json

    directory = Path(directory).resolve()
    index = load_unique_json(directory / "model.safetensors.index.json")["weight_map"]
    bindings = {}
    for key, (shape, dtype) in declarations.items():
        if key in ("expert_up", "expert_down"):
            role = key.removeprefix("expert_")
            for j in range(shape[0]):
                bindings[f"mtp.layers.1.mixer.experts.{j}.{role}_proj.weight"] = (key, j)
        else:
            bindings[key] = (key, None)
    if {key for key in index if key.startswith("mtp.")} != {
        key for key in bindings if key.startswith("mtp.")
    }:
        raise ValueError("incomplete or unexpected Lightning MTP tensors")
    weights = {}
    by_shard = {}
    for name in bindings:
        shard = index[name]
        if not shard.endswith(".safetensors") or Path(shard).name != shard:
            raise ValueError("invalid Lightning shard path")
        by_shard.setdefault(shard, []).append(name)
    for shard, names in by_shard.items():
        with safe_open(directory / shard, framework="np", device="cpu") as f:
            for name in names:
                key, j = bindings[name]
                shape, dtype = declarations[key]
                t = f.get_slice(name)
                expected = shape if j is None else shape[1:]
                storage = "F32" if name.endswith("e_score_correction_bias") else "BF16"
                if t.get_shape() != expected or t.get_dtype() != storage:
                    raise ValueError(f"invalid Lightning tensor {name}")
                tensor = _read_tensor(f, name, storage, dtype)
                if j is None:
                    weights[key] = tensor
                else:
                    if key not in weights:
                        weights[key] = np.empty(shape, dtype=tensor.dtype)
                    weights[key][j] = tensor
    return weights


def compile_draft(folder, config, rows, weights):
    """Compile one fixed prefix length. Each session owns a mutable, serialized arena."""
    import numpy as np

    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    graph, source, declarations = build_mtp(
        config, rows, packed=weights["lm_head.weight"].dtype == np.uint16
    )
    width, vocab = config["hidden_size"], config["vocab_size"]
    run, arena, view, _library = compile_checked_weight_graph(
        folder, graph, weights, declarations, source_config=source, file_backed=True
    )
    view("ranges", np.int32)[:] = [(0, end, end, end) for end in range(1, rows + 1)]

    def propose(ids, hidden):
        if len(ids) != rows or any(type(token) is not int or not 0 <= token < vocab for token in ids):
            raise ValueError("invalid Lightning token IDs")
        if hidden.shape != (rows, width) or hidden.dtype != np.float32 or not np.isfinite(hidden).all():
            raise ValueError("expected finite FP32 target states aligned with draft IDs")
        view("draft_ids", np.int32)[:] = ids
        view("hidden")[:] = hidden
        status = run(arena, len(arena))
        if status:
            raise RuntimeError(f"generated MTP returned {status}")
        return int(view("proposal", np.int32)[0])

    return propose, view
