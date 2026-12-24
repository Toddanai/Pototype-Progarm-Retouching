"""Test neural adapter inference semantics without downloading a model."""

import unittest
from pathlib import Path

import numpy as np

from portraitlab.ai_backend import NeuralRetoucher


class FakeSession:
    def __init__(self, map_value):
        self.map_value = map_value
        self.calls = 0
        self.last_input = None

    def run(self, _outputs, feed):
        self.calls += 1
        self.last_input = next(iter(feed.values()))
        return [np.full((1, 3, 512, 512), self.map_value, np.float32)]


class NeuralRetoucherTests(unittest.TestCase):
    def setUp(self):
        self.backend = NeuralRetoucher(Path("missing_test_models"))
        self.session = FakeSession(1.0)
        self.backend._session = self.session
        self.backend._input_name, self.backend._output_name = "image", "blend"
        self.image = np.full((100, 120, 3), [64, 128, 192], np.uint8)
        self.boxes = [(40, 30, 30, 40)]

    def test_original_texture_blend_map_contract_and_rgb_normalization(self):
        out = self.backend.retouch(self.image, self.boxes, 100)
        self.assertEqual(out.shape, self.image.shape)
        self.assertEqual(out.dtype, np.uint8)
        normalized = np.asarray([64, 128, 192], np.float32) / 127.5 - 1
        np.testing.assert_allclose(self.session.last_input[0, :, 250, 250], normalized, atol=1e-6)
        pixels = self.image[50, 55].astype(np.float32) / 255
        expected = np.clip((-pixels * pixels + 2 * pixels) * 255, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(out[50, 55], expected)
        np.testing.assert_array_equal(out[0], self.image[0])

    def test_strength_and_new_mask_reuse_full_strength_neural_cache(self):
        full = self.backend.retouch(self.image, self.boxes, 100)
        half = self.backend.retouch(self.image.copy(), self.boxes, 50)
        expected = np.rint(self.image.astype(float) + (full.astype(float) - self.image) * .5).astype(np.uint8)
        np.testing.assert_array_equal(half, expected)
        mask = np.zeros(self.image.shape[:2], np.uint8)
        mask[40:60, 50:60] = 255
        protected = self.backend.retouch(self.image, self.boxes, 100, mask)
        np.testing.assert_array_equal(protected[mask == 0], self.image[mask == 0])
        np.testing.assert_array_equal(protected[mask == 255], full[mask == 255])
        self.assertEqual(self.session.calls, 1)

    def test_content_change_invalidates_cache_and_corner_boxes_supported(self):
        self.backend.retouch(self.image, self.boxes)
        modified = self.image.copy()
        modified[0, 0, 0] += 1
        self.backend.retouch(modified, [{"bbox": (40, 30, 70, 70)}])
        self.assertEqual(self.session.calls, 2)

    def test_identity_and_absent_faces_do_not_load_model(self):
        for boxes, strength in [(self.boxes, 0), ([], 100), ([(-100, -100, 10, 10)], 100)]:
            np.testing.assert_array_equal(self.backend.retouch(self.image, boxes, strength), self.image)
        self.assertEqual(self.session.calls, 0)

    def test_input_validation_and_zero_mask(self):
        with self.assertRaises(ValueError):
            self.backend.retouch(self.image.astype(float), self.boxes)
        with self.assertRaises(ValueError):
            self.backend.retouch(self.image, self.boxes, skin_mask=np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            self.backend.retouch(self.image, self.boxes, strength=float("nan"))
        np.testing.assert_array_equal(
            self.backend.retouch(self.image, self.boxes, skin_mask=np.zeros(self.image.shape[:2])), self.image
        )
        self.assertEqual(self.session.calls, 0)


if __name__ == "__main__":
    unittest.main()
