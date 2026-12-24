"""Hair model tensor contract, head geometry and owned-cache safety checks."""
import tempfile
import unittest

import numpy as np

from portraitlab.hair_segment import HairSegmenter


class FakeSession:
    def __init__(self):
        self.calls = 0
        self.last_input = None

    def run(self, _outputs, feed):
        self.calls += 1
        self.last_input = next(iter(feed.values()))
        output = np.zeros((1, 19, 32, 32), np.float32)
        # Very large logits deliberately verify stable softmax, not overflow.
        output[:, :, :, :16] = 1000
        output[:, 17, :, :16] = 1010
        output[:, 1, :, 16:] = 10
        return [output]


class HairSegmenterTests(unittest.TestCase):
    def setUp(self):
        self.segmenter = HairSegmenter("missing_test_models")
        self.session = FakeSession()
        self.segmenter._session = self.session
        self.segmenter._input_name, self.segmenter._output_name = "input", "output"
        self.rgb = np.full((100, 150, 3), [20, 100, 200], np.uint8)

    def test_rgb_imagenet_normalization_nchw_and_hair_class(self):
        original = self.rgb.copy()
        mask = self.segmenter.segment(self.rgb)
        self.assertEqual(self.session.last_input.shape, (1, 3, 512, 512))
        self.assertEqual(self.session.last_input.dtype, np.float32)
        expected = (np.array([20, 100, 200]) / 255 - [.485, .456, .406]) / [.229, .224, .225]
        np.testing.assert_allclose(self.session.last_input[0, :, 100, 100], expected, rtol=1e-6)
        self.assertEqual(mask.shape, (100, 150))
        self.assertEqual(mask.dtype, np.float32)
        self.assertGreater(float(mask[25, 10]), .99)
        self.assertLess(float(mask[25, 140]), .001)
        np.testing.assert_array_equal(self.rgb, original)

    def test_head_rois_do_not_classify_outside_of_detected_heads(self):
        rgb = np.zeros((1000, 1400, 3), np.uint8)
        mask = self.segmenter.segment(rgb, [(600, 400, 100, 120)])
        left, top, right, bottom = self.segmenter._regions(rgb.shape, ((600, 400, 100, 120),))[0]
        self.assertLess(left, 600)
        self.assertLess(top, 400)
        self.assertGreater(right, 700)
        self.assertGreater(bottom, 520)
        self.assertTrue(np.all(mask[:top] == 0))
        self.assertTrue(np.all(mask[bottom:] == 0))
        self.assertGreater(float(mask[top:bottom, left:right].max()), .99)

    def test_multihead_union_and_changed_faces_invalidate_cache(self):
        rgb = np.zeros((1000, 1400, 3), np.uint8)
        a = (300, 300, 100, 120)
        b = (1000, 300, 100, 120)
        both = self.segmenter.segment(rgb, [a, b])
        self.assertEqual(self.session.calls, 2)
        self.segmenter.segment(rgb.copy(), [a, b])
        self.assertEqual(self.session.calls, 2)
        one = self.segmenter.segment(rgb, [a])
        self.assertEqual(self.session.calls, 3)
        self.assertGreater(float(both[300, 950]), .99)
        self.assertEqual(float(one[300, 950]), 0)

    def test_cache_does_not_leak_owned_arrays_and_accepts_noncontiguous_input(self):
        flipped = self.rgb[:, ::-1]
        mask = self.segmenter.segment(flipped)
        mask[:] = 0
        self.assertGreater(float(self.segmenter.segment(flipped.copy())[20, 10]), .99)
        self.assertEqual(self.session.calls, 1)
        changed = flipped.copy()
        changed[0, 0, 0] += 1
        self.segmenter.segment(changed)
        self.assertEqual(self.session.calls, 2)
        self.segmenter.clear_cache()
        self.segmenter.segment(changed)
        self.assertEqual(self.session.calls, 3)

    def test_invalid_tensors_and_coordinates_fail_explicitly(self):
        for bad in (np.zeros((4, 5, 3)), np.zeros((0, 5, 3), np.uint8), np.zeros((5, 5), np.uint8)):
            with self.assertRaises(ValueError):
                self.segmenter.segment(bad)
        for boxes in ([(0, 0, float("nan"), 3)], [(1, 2)], [{"bbox": (1, 2)}]):
            with self.assertRaises(ValueError):
                self.segmenter.segment(self.rgb, boxes)
        for output in (np.zeros((1, 18, 2, 2)), np.zeros((19, 2, 2)), np.full((1, 19, 2, 2), np.inf)):
            with self.assertRaises(RuntimeError):
                self.segmenter._decode_output(output)

    def test_bbox_mapping_matches_xywh_and_invalid_area_rejected(self):
        first = self.segmenter.segment(self.rgb, [(40, 20, 25, 30)])
        second = self.segmenter.segment(self.rgb, [{"bbox": (40, 20, 65, 50)}])
        np.testing.assert_array_equal(first, second)
        self.assertEqual(self.session.calls, 1)
        with self.assertRaises(ValueError):
            self.segmenter.segment(self.rgb, [(20, 20, -2, 10)])

    def test_missing_model_raises_instead_of_geometric_fallback(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            segmenter = HairSegmenter(folder)
            self.assertFalse(segmenter.available)
            with self.assertRaisesRegex(RuntimeError, "model is missing"):
                segmenter.segment(self.rgb)


if __name__ == "__main__":
    unittest.main()
