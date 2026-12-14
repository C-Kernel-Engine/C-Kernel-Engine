"""One fixed-capacity decoder and one Markov circuit per serialized session."""

from collections import OrderedDict
import shutil
import tempfile
from pathlib import Path

from version.v8.scripts.build_markov_mtp_v8 import compile_markov_mtp
from version.v8.scripts.build_zaya_decoder_v8 import build_decoder
from version.v8.scripts.compile_checked_bundle_v8 import SharedWeightArena, compile_checked_weight_graph
from version.v8.scripts.zaya_packed_weights_v8 import PackedDecoderWeights
from version.v8.scripts.zaya_single_forward_v8 import committed_history, stage_block


class ResidentDecoder:
    """Right-align the live KV suffix so the anchor always starts at capacity."""

    def __init__(self, directory, geometry, capacity, weights, w1, w2, rope):
        if type(capacity) is not int or not 1 <= capacity <= 2048:
            raise ValueError("invalid context capacity")
        self.directory = directory
        self.geometry = geometry
        self.shared = SharedWeightArena()
        self.prefills = OrderedDict()
        self.on_prefill_build = None
        self.capacity = capacity
        self.layers = geometry["layers"]
        self.vocab = geometry["vocab"]
        self.rope = rope
        graph, config, schema = build_decoder(24, diffusion=True, prefix_rows=capacity, **geometry)
        if geometry.get("packed"):
            weights = PackedDecoderWeights(graph, weights)
        directory.mkdir(parents=True)
        self.mtp = compile_markov_mtp(directory / "markov", w1, w2)
        self.run, self.arena, self.view, self.library = compile_checked_weight_graph(
            directory, graph, weights, schema, source_config=config, shared_arena=self.shared
        )
        self.reset()

    def layer(self, index, name):
        return self.view(f"layer_{index}__{name}", "uint16")

    def reset(self):
        self.position = 0
        for i in range(self.layers):
            for name in ("qk_history", "v_history", "prefix_key", "prefix_value"):
                self.layer(i, name).fill(0)

    def advance(self, count):
        """Consume only input rows. The next predicted anchor has no KV yet."""
        if not 1 <= count <= 8 or self.position + count > self.capacity:
            raise ValueError("invalid retained row count")
        for i in range(self.layers):
            for name in ("qk", "v"):
                history = self.layer(i, name + "_history")
                history[:] = self.layer(i, name + "_padded")[count : count + len(history)]
            for name in ("key", "value"):
                cache = self.layer(i, "prefix_" + name)
                cache[:] = self.layer(i, "memory_" + name)[count : count + self.capacity]
        self.position += count

    def evaluate(self, tokens):
        if not 1 <= len(tokens) <= 8 or self.position >= self.capacity:
            raise ValueError("invalid input block")
        cos, sin = (table[self.position : self.position + 17] for table in self.rope)
        stage_block(
            self.view, tokens[:1], tokens[1:] + [4] * (8 - len(tokens)), cos, sin, self.vocab, self.capacity
        )
        self.view("ranges", "int32")[:, 0] = self.capacity - self.position
        status = self.run(self.arena, len(self.arena))
        if status:
            raise RuntimeError(f"generated decoder failed with status {status}")
        return self.view("readout_logits", "uint16"), self.view("draft_logits", "uint16")

    def prefill(self, prompt):
        """Pack all prompt routes together, as in the publisher's prefill."""
        length = len(prompt)
        if length not in self.prefills:
            graph, config, schema = build_decoder(length + 23, diffusion=True, **self.geometry)
            folder = Path(tempfile.mkdtemp(prefix=f"prefill-{length}-", dir=self.directory))
            bundle = compile_checked_weight_graph(
                folder, graph, self.shared.weights, schema, source_config=config, shared_arena=self.shared
            )
            self.prefills[length] = (folder, bundle)
            if len(self.prefills) > 2:
                shutil.rmtree(self.prefills.popitem(last=False)[1][0])
            if self.on_prefill_build:
                self.on_prefill_build(folder)
        self.prefills.move_to_end(length)
        _, (run, arena, view, library) = self.prefills[length]
        for index in range(self.layers):
            for name in ("qk_history", "v_history"):
                view(f"layer_{index}__{name}", "uint16").fill(0)
        stage_block(view, prompt, [4] * 7, *self.rope, self.vocab)
        status = run(arena, len(arena))
        if status:
            raise RuntimeError(f"generated prefill failed with status {status}")
        target = view("readout_logits", "uint16")
        canvas = view("draft_logits", "uint16")
        ids, proposals, _ = self.mtp(target, canvas, [])
        return ids, proposals, target, view

    def blocks(self, prompt, budget, cancelled=lambda: False):
        """Yield verified IDs and borrowed target rows. A new request always resets history."""
        if not prompt or budget <= 0 or len(prompt) + budget > self.capacity:
            raise ValueError("prompt and output budget must fit context")
        if cancelled():
            return
        ids, drafts, target, view = self.prefill(prompt)
        if cancelled():
            return
        yield ids, target, []
        budget -= 1
        if not budget or cancelled():
            return
        # The two plans own the same storage. Snapshot before resetting decode scratch.
        history = committed_history(view, self.layers, 0, len(prompt), ids)
        self.reset()
        self.position = len(prompt)
        for i, layer in enumerate(history):
            for name, rows in layer.items():
                self.layer(i, name)[-len(rows) :] = rows
        anchor = ids[-1]
        while budget > 0 and not cancelled():
            target, canvas = self.evaluate([anchor, *drafts])
            ids, proposals, _ = self.mtp(target, canvas, drafts)
            if cancelled():
                return
            yield ids[:budget], target, drafts
            budget -= len(ids)
            if budget > 0:
                self.advance(len(ids))
                anchor, drafts = ids[-1], proposals
