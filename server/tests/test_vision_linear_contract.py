import unittest
from types import SimpleNamespace

from server.vision_worker import _check_loaded_position_policy, _split_visual_template


class VisionLinearContractTests(unittest.TestCase):
    def test_placeholder_becomes_ordered_span(self):
        self.assertEqual(_split_visual_template('a<image>b', '<image>'), ('a', 'b'))
        self.assertEqual(_split_visual_template('a<image>b', '<image>', {
            'image_begin_marker': '<begin>', 'image_end_marker': '<end>',
        }), ('a<begin>', '<end>b'))

    def test_missing_duplicate_and_already_wrapped_markers_rejected(self):
        span = {'image_begin_marker': '<begin>', 'image_end_marker': '<end>'}
        for rendered, contract in (
            ('ab', span), ('a<image><image>b', span),
            ('a<begin><image><end>b', span), ('a<image>b', {}),
            ('a<image>b', dict(span, image_begin_marker='<image>')),
        ):
            with self.subTest(rendered=rendered, contract=contract), self.assertRaises(ValueError):
                _split_visual_template(rendered, '<image>', contract)

    def test_linear_requires_loaded_attestation_and_legacy_grid_still_works(self):
        for exported, declared, works in (
            (None, 'mrope_2d', True), (None, 'linear', False),
            (1, 'mrope_2d', True), (1, 'linear', False),
            (2, 'mrope_2d', False), (2, 'linear', True), (77, 'linear', False),
        ):
            with self.subTest(exported=exported, declared=declared):
                model = SimpleNamespace()
                if exported is not None:
                    model.ck_model_get_visual_position_policy = lambda: exported
                if works:
                    _check_loaded_position_policy(model, declared)
                else:
                    with self.assertRaisesRegex(ValueError, 'loaded decoder'):
                        _check_loaded_position_policy(model, declared)

