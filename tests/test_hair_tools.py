import unittest

import cv2
import numpy as np

from portraitlab.hair_tools import HairSettings, clean_hair


class HairToolsTests(unittest.TestCase):
    def strand(self, light=False):
        rgb = np.full((160, 200, 3), 35 if light else 218, np.uint8)
        cv2.line(rgb, (40, 35), (150, 110), (220, 220, 220) if light else (35, 35, 35), 1, cv2.LINE_AA)
        selection = np.zeros(rgb.shape[:2], np.float32)
        selection[18:132, 25:170] = 1
        return rgb, selection

    def test_dark_and_light_strands_removed_without_changing_source(self):
        for light in (False, True):
            rgb, selection = self.strand(light)
            original, original_selection = rgb.copy(), selection.copy()
            result, actual = clean_hair(rgb, selection, HairSettings(100))
            before = np.abs(rgb.astype(float) - (35 if light else 218)).mean()
            after = np.abs(result.astype(float) - (35 if light else 218)).mean()
            self.assertLess(after, before * .15)
            self.assertGreater(np.count_nonzero(actual), 100)
            np.testing.assert_array_equal(result[actual == 0], rgb[actual == 0])
            np.testing.assert_array_equal(rgb, original)
            np.testing.assert_array_equal(selection, original_selection)

    def test_thick_object_and_straight_main_edge_preserved_in_fine_mode(self):
        rgb = np.full((160, 200, 3), 220, np.uint8)
        rgb[30:125, 60:125] = 25
        result, actual = clean_hair(rgb, np.ones(rgb.shape[:2]), HairSettings(100, width=4))
        np.testing.assert_array_equal(result, rgb)
        self.assertFalse(np.any(actual))

    def test_skin_protection_and_deliberate_override(self):
        rgb, selection = self.strand()
        skin = np.ones(rgb.shape[:2], np.float32)
        result, actual = clean_hair(rgb, selection, HairSettings(100), skin)
        np.testing.assert_array_equal(result, rgb)
        self.assertFalse(np.any(actual))
        unprotected, actual = clean_hair(rgb, selection, HairSettings(100, protect_skin=False), skin)
        self.assertTrue(np.any(unprotected != rgb))
        self.assertTrue(np.any(actual))

    def test_zero_strength_empty_selection_and_independent_copy(self):
        rgb, selection = self.strand()
        for mask, settings in ((selection, HairSettings()),
                               (np.zeros_like(selection), HairSettings(100))):
            result, actual = clean_hair(rgb, mask, settings)
            np.testing.assert_array_equal(result, rgb)
            self.assertFalse(np.any(actual))
            self.assertFalse(np.shares_memory(result, rgb))

    def test_manual_mode_obeys_soft_selection_and_exact_outside(self):
        rgb, selection = self.strand()
        narrow = np.zeros_like(selection)
        cv2.line(narrow, (40, 35), (150, 110), 1.0, 5)
        soft = narrow * .5
        full, _ = clean_hair(rgb, narrow, HairSettings(100, mode="all"))
        result, actual = clean_hair(rgb, soft, HairSettings(100, mode="all"))
        np.testing.assert_array_equal(result[actual == 0], rgb[actual == 0])
        np.testing.assert_allclose(result[soft > 0].astype(float),
                                   (rgb[soft > 0].astype(float) + full[soft > 0]) / 2, atol=1)
        np.testing.assert_array_equal(actual, soft)

    def test_noncontiguous_rgb_and_masks(self):
        rgb, selection = self.strand()
        view = rgb[:, ::-1]
        result, actual = clean_hair(view, selection[:, ::-1], HairSettings(100))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(result.flags.c_contiguous)
        self.assertTrue(np.any(result != view))

    def test_dense_hair_texture_is_protected_even_inside_painted_zone(self):
        rgb = np.full((240, 320, 3), 210, np.uint8)
        rgb[80:220, 70:270] = 35
        for x in range(72, 269, 2):
            rgb[80:220, x] = 100
        result, actual = clean_hair(rgb, np.ones(rgb.shape[:2]), HairSettings(100))
        # A dense field of fine lines is the hairstyle, not isolated wisps.
        np.testing.assert_array_equal(result[95:205, 85:255], rgb[95:205, 85:255])
        self.assertFalse(np.any(actual[95:205, 85:255]))

    def test_width_scales_for_preview_and_full_resolution(self):
        rgb = np.full((900, 1400, 3), 215, np.uint8)
        cv2.line(rgb, (280, 210), (1070, 550), (30, 30, 30), 3, cv2.LINE_AA)
        selection = np.zeros(rgb.shape[:2], np.float32)
        selection[170:600, 230:1120] = 1
        small = cv2.resize(rgb, (700, 450), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(selection, (700, 450), interpolation=cv2.INTER_AREA)
        full_result, _ = clean_hair(rgb, selection, HairSettings(100, width=4))
        preview_result, _ = clean_hair(small, small_mask, HairSettings(100, width=4))
        reduced_full = cv2.resize(full_result, (700, 450), interpolation=cv2.INTER_AREA)
        for source, repaired in ((rgb, full_result), (small, preview_result)):
            before = np.abs(source.astype(float) - 215).sum()
            after = np.abs(repaired.astype(float) - 215).sum()
            self.assertLess(after, before * .06)
        self.assertLess(np.abs(reduced_full.astype(float) - preview_result).mean(), .05)

    def test_entire_image_selection_without_context_is_identity(self):
        rgb, selection = self.strand()
        result, actual = clean_hair(rgb, np.ones_like(selection), HairSettings(100, mode="all"))
        np.testing.assert_array_equal(result, rgb)
        self.assertFalse(np.any(actual))

    def test_validation(self):
        rgb, selection = self.strand()
        for kwargs in ({"strength": -1}, {"strength": float("nan")},
                       {"width": 0}, {"width": 17}, {"mode": "automatic"}):
            with self.assertRaises(ValueError):
                HairSettings(**kwargs)
        for invalid in (np.ones((2, 3)), np.full_like(selection, np.nan),
                        np.full_like(selection, 1.1)):
            with self.assertRaises(ValueError):
                clean_hair(rgb, invalid, HairSettings())
        with self.assertRaises(ValueError):
            clean_hair(rgb.astype(np.float32), selection, HairSettings())
        with self.assertRaises(ValueError):
            clean_hair(rgb, selection, HairSettings(), np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()
