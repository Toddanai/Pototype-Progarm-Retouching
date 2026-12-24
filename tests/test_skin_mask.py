"""Skin matte contract checks with deterministic fake ONNX output."""

import unittest

import numpy as np

from portraitlab.skin_mask import SkinSegmenter


class FakeSession:
    def __init__(self):
        self.calls = 0
        self.last_input = None

    def run(self, _outputs, feed):
        self.calls += 1
        self.last_input = next(iter(feed.values()))
        height, width = self.last_input.shape[:2]
        # Different color channels ensure the last is deliberately selected.
        output = np.zeros((height, width, 4), np.float32)
        output[..., 0] = 255
        output[:, width // 2:, -1] = 255
        return [output]


class SkinSegmenterTests(unittest.TestCase):
    def setUp(self):
        self.segmenter = SkinSegmenter("missing_test_models", edge_threshold=0)
        self.session = FakeSession()
        self.segmenter._session = self.session
        self.segmenter._input_name, self.segmenter._output_name = "input_image", "output_png"
        self.rgb = np.full((100, 150, 3), [20, 100, 200], np.uint8)

    def test_rgb_hwc_float_pixels_and_last_channel_decoding(self):
        mask = self.segmenter.segment(self.rgb)
        self.assertEqual(self.session.last_input.shape, (533, 800, 3))
        self.assertEqual(self.session.last_input.dtype, np.float32)
        np.testing.assert_array_equal(self.session.last_input[200, 200], [20, 100, 200])
        self.assertEqual(mask.shape, self.rgb.shape[:2])
        self.assertEqual(mask.dtype, np.float32)
        self.assertEqual(float(mask[20, 10]), 0)
        self.assertEqual(float(mask[20, 140]), 1)

    def test_face_guards_change_without_repeating_inference(self):
        raw = self.segmenter.segment(self.rgb)
        guarded = self.segmenter.segment(self.rgb.copy(), [(80, 10, 60, 80)])
        self.assertEqual(float(raw[42, 99]), 1)
        self.assertEqual(float(guarded[42, 99]), 0)
        self.assertEqual(float(guarded[80, 148]), 1)
        self.assertEqual(self.session.calls, 1)

    def test_cache_protects_ownership_and_invalidates_changed_pixels(self):
        mask = self.segmenter.segment(self.rgb)
        mask[:] = 0
        self.assertEqual(float(self.segmenter.segment(self.rgb)[20, 140]), 1)
        self.rgb[0, 0, 0] += 1
        self.segmenter.segment(self.rgb)
        self.assertEqual(self.session.calls, 2)

    def test_decode_contract_rejects_wrong_layout_and_nonfinite_pixels(self):
        with self.assertRaises(RuntimeError):
            self.segmenter._decode_output(np.zeros((1, 3, 512, 512)))
        with self.assertRaises(RuntimeError):
            self.segmenter._decode_output(np.full((5, 5, 3), np.nan))
        with self.assertRaises(RuntimeError):
            self.segmenter._decode_output(np.full((5, 5, 3), 300))

    def test_bad_inputs_and_direct_fractional_decode(self):
        with self.assertRaises(ValueError):
            self.segmenter.segment(self.rgb.astype(float))
        with self.assertRaises(ValueError):
            SkinSegmenter("models", edge_threshold=1)
        output = np.full((3, 4, 3), 127.5, np.float32)
        np.testing.assert_array_equal(self.segmenter._decode_output(output), np.full((3, 4), .5))


if __name__ == "__main__":
    unittest.main()
