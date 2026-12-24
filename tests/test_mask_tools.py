import unittest
import cv2
import numpy as np
from portraitlab.mask_tools import MaskStroke, apply_strokes


class MaskToolsTests(unittest.TestCase):
    def test_add_erase_centers_and_untouched_source(self):
        base = np.full((100, 140), .25, np.float32)
        original = base.copy()
        result = apply_strokes(base, [MaskStroke(((.5, .5),), .1), MaskStroke(((.8, .5),), .08, erase=True)])
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(float(result[50, 70]), 1)
        self.assertEqual(float(result[50, 112]), 0)
        np.testing.assert_array_equal(result[:20], base[:20])
        np.testing.assert_array_equal(base, original)

    def test_sparse_stroke_has_no_gaps_or_density_dependence(self):
        base = np.zeros((120, 200), np.float32)
        sparse = MaskStroke(((.1, .5), (.9, .5)), .025, opacity=.6)
        dense = MaskStroke(tuple((float(x), .5) for x in np.linspace(.1, .9, 41)), .025, opacity=.6)
        result = apply_strokes(base, [sparse])
        np.testing.assert_allclose(result[60, 20:180], .6, atol=1e-7)
        np.testing.assert_allclose(result, apply_strokes(base, [dense]), atol=2e-6)

    def test_repeated_points_do_not_accumulate_inside_one_gesture(self):
        base = np.zeros((80, 80), np.float32)
        one = MaskStroke(((.5, .5),), .15, opacity=.4)
        repeated = MaskStroke(((.5, .5),) * 5, .15, opacity=.4)
        np.testing.assert_array_equal(apply_strokes(base, [one]), apply_strokes(base, [repeated]))
        self.assertAlmostEqual(float(apply_strokes(base, [one, one])[40, 40]), .64, places=6)

    def test_soft_brush_clips_to_image_boundary(self):
        base = np.zeros((100, 100), np.float32)
        result = apply_strokes(base, [MaskStroke(((0, 0),), .2, hardness=.3)])
        self.assertEqual(float(result[0, 0]), 1)
        self.assertTrue(0 < float(result[0, 12]) < 1)
        self.assertEqual(float(result[0, 22]), 0)
        self.assertEqual(float(result[-1, -1]), 0)
        self.assertTrue(np.isfinite(result).all())

    def test_normalized_strokes_fit_preview_and_export(self):
        stroke = MaskStroke(((.18, .25), (.62, .7), (.85, .42)), .065, hardness=.35)
        preview = apply_strokes(np.zeros((120, 180), np.float32), [stroke])
        full = apply_strokes(np.zeros((480, 720), np.float32), [stroke])
        reduced = cv2.resize(full, (180, 120), interpolation=cv2.INTER_AREA)
        self.assertLess(float(np.abs(preview - reduced).mean()), .0007)
        self.assertLess(float(np.abs(preview - reduced).max()), .025)

    def test_validation_and_independent_result(self):
        base = np.full((10, 20), .4, np.float32)
        result = apply_strokes(base, [])
        result[0, 0] = 1
        self.assertEqual(float(base[0, 0]), float(np.float32(.4)))
        for kwargs in ({'points': ((-1, 0),), 'radius': .1}, {'points': ((.5, .5),), 'radius': 0}, {'points': ((.5, .5),), 'radius': .1, 'opacity': 2}):
            with self.assertRaises(ValueError):
                MaskStroke(**kwargs)
        with self.assertRaises(ValueError):
            apply_strokes(np.full((4, 4), np.nan), [])
        with self.assertRaises(ValueError):
            apply_strokes(np.zeros((4, 4, 1)), [])
