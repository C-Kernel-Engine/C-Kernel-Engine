"""Fault injection for checkpoint memory evidence, without checkpoint files."""

import unittest
from copy import deepcopy

from tests.bienenelfe_replay.memory import Guarded, SavedLayers, audit_regions


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.layout = dict(
            memory=dict(
                arena=dict(
                    mode="region", total_size=40, weights_base=8, activations_base=24
                ),
                weights=dict(
                    size=16,
                    base_offset=8,
                    entries=[dict(name="w", offset=0, abs_offset=8, size=16)],
                ),
                activations=dict(
                    size=16,
                    buffers=[
                        dict(name="b", offset=8, abs_offset=32, size=8),
                        dict(name="a", offset=0, abs_offset=24, size=8),
                    ],
                ),
            )
        )

    def test_disjoint_unsorted_ranges(self):
        result = audit_regions(self.layout, 40)
        self.assertEqual(result["activations"], dict(count=2, bytes=16))
        with self.assertRaises(ValueError):
            audit_regions(self.layout, 39)

    def test_invalid_buffer(self):
        for change in (
            dict(offset=7, abs_offset=31),
            dict(abs_offset=33),
            dict(size=0),
            dict(size=9),
            dict(offset=-1),
            dict(size=True),
        ):
            layout = deepcopy(self.layout)
            layout["memory"]["activations"]["buffers"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_regions(layout)

    def test_regions_cannot_overlap_or_escape(self):
        for area, field, value in (
            ("arena", "total_size", 39),
            ("weights", "size", 17),
            ("weights", "base_offset", 7),
            ("activations", "buffers", []),
        ):
            layout = deepcopy(self.layout)
            layout["memory"][area][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_regions(layout)

    def test_both_guards(self):
        for index in (63, -64):
            buffer = Guarded(16)
            buffer.data.fill(1)
            buffer.check()
            buffer.storage[index] ^= 1
            with self.assertRaisesRegex(ValueError, "boundary"):
                buffer.check()

    def test_saved_layer_corruption(self):
        tape = bytearray(8)
        tracker = SavedLayers(tape, 2, 4)
        tracker.event(0, -1)
        tracker.event(1, -1)
        tape[3] = 1
        tracker.event(1, -4)
        with self.assertRaisesRegex(ValueError, "layer 0"):
            tracker.event(0, -4)

    def test_missing_or_reordered_layers(self):
        tracker = SavedLayers(bytearray(8), 2, 4)
        tracker.event(0, -1)
        tracker.event(1, -1)
        with self.assertRaisesRegex(ValueError, "order"):
            tracker.event(0, -4)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tracker.finish()

    def test_memory_evidence_required_by_path(self):
        from tests.bienenelfe_replay import certify

        for model in certify.MODELS:
            with self.subTest(model=model):
                required = certify.required(model)
                self.assertIn("memory_layout", required)
                self.assertEqual("memory_planning" in required, model in certify.NATIVE)
                self.assertEqual("cache_bounds" in required, model in certify.REFERENCE)
                self.assertEqual(
                    "activation_retention" in required,
                    model in {"bienenelfe-mini", "minicpm5-2b", "marco-mini-base"},
                )

    def test_nonlayer_events_cannot_complete_reverse(self):
        tracker = SavedLayers(bytearray(8), 2, 4)
        tracker.event(0, -1)
        tracker.event(1, -1)
        tracker.event(2, -4)
        tracker.event(1, -3)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tracker.finish()
        tracker.event(1, -4)
        tracker.event(0, -4)
        self.assertEqual(tracker.finish()["verified_layers"], 2)

    def test_planner_cannot_self_certify_capacity(self):
        plan = dict(
            status="PASS",
            activation_buffer_count=2,
            arena_bytes=16,
            writes=[
                dict(buffer="a", relative_offset=2, required_bytes=6, available_bytes=6)
            ],
        )
        self.layout["validation"] = dict(activation_memory=plan)
        audit_regions(self.layout)
        for change in (
            dict(required_bytes=7, available_bytes=7),
            dict(buffer="missing"),
            dict(relative_offset=-1),
            dict(required_bytes=0),
        ):
            layout = deepcopy(self.layout)
            layout["validation"]["activation_memory"]["writes"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_regions(layout)
