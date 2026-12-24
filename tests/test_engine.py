"""Meaningful synthetic invariants, runnable with `python -m unittest discover`."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2
from PIL import Image, ImageCms

from portraitlab.engine import RetouchSettings, detect_skin_mask, load_image, load_reference_profile, process, save_image


def image_temp_dir():
    # Keep test artifacts within the workspace even under Windows sandbox TEMP.
    parent = Path(__file__).resolve().parents[3] / "work" / "portraitlab-engine-tests"
    parent.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=parent)


class EngineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(410)
        self.rgb = rng.integers(45, 220, size=(83, 117, 3), dtype=np.uint8)

    def test_neutral_is_exact_and_does_not_share_mutable_memory(self):
        result = process(self.rgb, RetouchSettings())
        np.testing.assert_array_equal(result, self.rgb)
        self.assertFalse(np.shares_memory(result, self.rgb))

    def test_skin_effects_are_exactly_confined_to_mask(self):
        original = self.rgb.copy()
        mask = np.zeros(self.rgb.shape[:2], np.float32)
        mask[20:65, 30:90] = 1
        mask[35:40, 42:48] = 0  # protected feature inside skin
        result = process(self.rgb, RetouchSettings(80, 80, 65), mask)
        np.testing.assert_array_equal(result[mask == 0], self.rgb[mask == 0])
        np.testing.assert_array_equal(original, self.rgb)
        self.assertTrue(np.any(result[mask == 1] != self.rgb[mask == 1]))
        self.assertEqual(result.shape, self.rgb.shape)

    def test_zero_mask_never_retouches_background(self):
        result = process(self.rgb, RetouchSettings(100, 100, 100), np.zeros(self.rgb.shape[:2]))
        np.testing.assert_array_equal(result, self.rgb)

    def test_positive_exposure_raises_midtones(self):
        image = np.full((19, 31, 3), 90, np.uint8)
        output = process(image, RetouchSettings(exposure=1))
        self.assertTrue(np.all(output > image))
        # A physical +1 EV in linear light is around 128 for encoded 90.
        self.assertTrue(125 <= int(output[0, 0, 0]) <= 130)

    def test_all_controls_keep_dtype_bounds_and_odd_dimensions(self):
        settings = RetouchSettings(skin_smooth=100, blemish=100, skin_tone=100,
                                  reference_style=100, exposure=2, contrast=100,
                                  warmth=100, saturation=100, skin_light=100, skin_shadows=100)
        output = process(self.rgb, settings, np.ones(self.rgb.shape[:2]))
        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(output.shape, self.rgb.shape)

    def test_invalid_settings_and_mask_rejected(self):
        for settings in ({"exposure": 3}, {"warmth": float("nan")}, {"skin_smooth": -1},
                         {"reference_style": 101}, {"reference_style": -1}):
            with self.assertRaises(ValueError):
                RetouchSettings(**settings)
        with self.assertRaises(ValueError):
            process(self.rgb, RetouchSettings(skin_smooth=50), np.ones((2, 3)))

    def test_new_skin_controls_default_zero_and_reject_invalid_values(self):
        old_preset = {"skin_smooth": 20, "skin_tone": 10, "reference_style": 30}
        settings = RetouchSettings(**old_preset)
        self.assertEqual(settings.skin_light, 0)
        self.assertEqual(settings.skin_shadows, 0)
        for name in ("skin_light", "skin_shadows"):
            for value in (-1, 101, float("nan")):
                with self.assertRaises(ValueError):
                    RetouchSettings(**{name: value})
        mask = np.ones(self.rgb.shape[:2], np.float32)
        np.testing.assert_array_equal(process(self.rgb, settings, mask), process(self.rgb, RetouchSettings(**old_preset, skin_light=0, skin_shadows=0), mask))

    def test_skin_light_brightens_only_skin_preserving_color(self):
        image = np.full((113, 157, 3), (12, 35, 220), np.uint8)
        mask = np.zeros(image.shape[:2], np.float32)
        mask[20:95, 35:120] = 1
        image[mask == 1] = (160, 115, 90)
        original = image.copy()
        output = process(image, RetouchSettings(skin_light=100), mask)
        before = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        after = cv2.cvtColor(output.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        change = after[mask == 1] - before[mask == 1]
        self.assertGreater(float(np.median(change[:, 0])), 7)
        self.assertLessEqual(float(change[:, 0].max()), 8.5)
        self.assertLessEqual(float(np.abs(change[:, 1:]).max()), .8)
        np.testing.assert_array_equal(output[mask == 0], original[mask == 0])
        np.testing.assert_array_equal(image, original)

    def test_skin_light_tapers_highlights(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (11, 1, 3))
        output = process(ramp, RetouchSettings(skin_light=100), np.ones(ramp.shape[:2], np.float32))
        before = cv2.cvtColor(ramp.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        after = cv2.cvtColor(output.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        lift = after[..., 0] - before[..., 0]
        self.assertLessEqual(float(lift.max()), 8.5)
        self.assertLess(float(lift[0, 245]), float(lift[0, 120]))
        self.assertLessEqual(abs(float(lift[0, 255])), .01)

    def test_skin_shadows_flat_skin_exact_beside_dark_clothing(self):
        image = np.full((119, 163, 3), (2, 2, 2), np.uint8)
        mask = np.zeros(image.shape[:2], np.float32)
        mask[25:95, 35:130] = 1
        image[mask == 1] = (175, 125, 95)
        output = process(image, RetouchSettings(skin_shadows=100), mask)
        np.testing.assert_array_equal(output, image)

    def test_skin_shadows_lifts_dark_patch_and_protects_features(self):
        image = np.full((161, 223, 3), 170, np.uint8)
        mask = np.zeros(image.shape[:2], np.float32)
        mask[20:140, 30:195] = 1
        image[70:77, 85:115] = 125
        mask[73:76, 98:102] = 0
        image[73:76, 98:102] = 15
        original = image.copy()
        output = process(image, RetouchSettings(skin_shadows=100), mask)
        self.assertGreater(int(output[72, 94, 0]), int(image[72, 94, 0]))
        np.testing.assert_array_equal(output[35:50, 50:70], image[35:50, 50:70])
        np.testing.assert_array_equal(output[mask == 0], image[mask == 0])
        np.testing.assert_array_equal(image, original)
        before = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        after = cv2.cvtColor(output.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        self.assertLessEqual(float((after[..., 0] - before[..., 0])[mask == 1].max()), 5.5)

    def test_new_skin_controls_zero_mask_exact(self):
        output = process(self.rgb, RetouchSettings(skin_light=100, skin_shadows=100), np.zeros(self.rgb.shape[:2], np.float32))
        np.testing.assert_array_equal(output, self.rgb)

    def test_detection_no_face_means_zero_mask(self):
        image = np.full((240, 320, 3), 128, np.uint8)
        mask, boxes = detect_skin_mask(image)
        self.assertEqual(boxes, [])
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertFalse(np.any(mask))

    def test_multi_face_masks_protect_eyes_and_mouth(self):
        class Detector:
            def setInputSize(self, dimensions):
                self.dimensions = dimensions

            def detect(self, image):
                faces = np.zeros((2, 15), np.float32)
                faces[:, :4] = [(10, 10, 100, 120), (180, 10, 100, 120)]
                faces[:, -1] = 1
                return 1, faces

        with patch("portraitlab.engine._yunet_detector", return_value=Detector()), patch("portraitlab.engine.Path.is_file", return_value=True):
            mask, boxes = detect_skin_mask(np.full((180, 320, 3), 160, np.uint8))
        self.assertEqual(len(boxes), 2)
        for x, y, w, h in boxes:
            self.assertEqual(mask[y + round(.4*h), x + round(.31*w)], 0)
            self.assertEqual(mask[y + round(.76*h), x + round(.5*w)], 0)
            self.assertGreater(mask[y + round(.6*h), x + round(.5*w)], .5)
        self.assertEqual(mask[170, 150], 0)

    def test_zero_reference_strength_is_exact_without_loading_profile(self):
        with patch("portraitlab.engine.load_reference_profile", side_effect=AssertionError("neutral render must not load profile")):
            output = process(self.rgb, RetouchSettings(reference_style=0))
        np.testing.assert_array_equal(output, self.rgb)
        self.assertFalse(np.shares_memory(output, self.rgb))

    def test_reference_style_keeps_protected_background_and_input_exact(self):
        mask = np.zeros(self.rgb.shape[:2], np.float32)
        mask[15:70, 20:100] = 1
        mask[30:40, 40:55] = 0
        original = self.rgb.copy()
        output = process(self.rgb, RetouchSettings(reference_style=100), mask)
        np.testing.assert_array_equal(output[mask == 0], original[mask == 0])
        np.testing.assert_array_equal(self.rgb, original)
        self.assertTrue(np.any(output[mask == 1] != original[mask == 1]))
        empty = process(self.rgb, RetouchSettings(reference_style=100), np.zeros_like(mask))
        np.testing.assert_array_equal(empty, original)

    def test_shipped_profile_is_finite_bounded_and_monotonic(self):
        profile = load_reference_profile()
        knots = np.array(profile["luma_knots"], np.float64)
        delta = np.array(profile["luma_delta"], np.float64)
        self.assertTrue(np.isfinite(knots).all() and np.isfinite(delta).all())
        self.assertEqual((knots[0], knots[-1]), (0, 100))
        self.assertTrue(np.all(np.diff(knots) > 0))
        self.assertTrue(np.all(np.diff(knots + delta) >= 0))
        self.assertTrue(np.all((delta >= -3) & (delta <= 8)))
        self.assertLessEqual(abs(profile["a_shift"]), 3)
        self.assertLessEqual(abs(profile["b_shift"]), 3)
        self.assertFalse(set(profile["calibration_pair_ids"]) & set(profile["validation_pair_ids"]))

    def test_reference_style_handles_black_white_and_odd_rgb_dimensions(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (9, 1, 3))
        output = process(ramp, RetouchSettings(reference_style=100), np.ones(ramp.shape[:2], np.float32))
        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(output.shape, ramp.shape)
        self.assertTrue(np.isfinite(output).all())
        self.assertGreaterEqual(int(output.min()), 0)
        self.assertLessEqual(int(output.max()), 255)

    def test_skin_tone_does_not_pull_blue_clothing_into_uniform_skin(self):
        image = np.full((91, 111, 3), (8, 35, 240), np.uint8)
        mask = np.zeros(image.shape[:2], np.float32)
        mask[20:70, 30:80] = 1
        image[mask == 1] = (180, 125, 95)
        output = process(image, RetouchSettings(skin_tone=100), mask)
        # The selected skin already has perfectly even chroma. Its boundary
        # must stay that color despite the saturated blue immediately outside.
        maximum_change = int(np.abs(output[mask == 1].astype(np.int16) - image[mask == 1]).max())
        self.assertLessEqual(maximum_change, 1)
        np.testing.assert_array_equal(output[mask == 0], image[mask == 0])

    def test_png_exact_roundtrip_and_srgb_icc_preserved(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        with image_temp_dir() as temporary:
            path = Path(temporary) / "portrait.png"
            save_image(path, self.rgb, {"icc_profile": profile})
            loaded, metadata = load_image(path)
            np.testing.assert_array_equal(loaded, self.rgb)
            exported_profile = ImageCms.ImageCmsProfile(__import__("io").BytesIO(metadata["icc_profile"]))
            self.assertIn("sRGB", ImageCms.getProfileDescription(exported_profile))
            with self.assertRaises(FileExistsError):
                save_image(path, loaded, metadata)

    def test_exif_orientation_applied_once_and_jpeg_dimensions_preserved(self):
        with image_temp_dir() as temporary:
            source = Path(temporary) / "source.jpg"
            target = Path(temporary) / "export.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.fromarray(self.rgb).save(source, exif=exif, quality=95)
            pixels, metadata = load_image(source)
            self.assertEqual(pixels.shape, (117, 83, 3))
            save_image(target, pixels, metadata)
            exported, _ = load_image(target)
            self.assertEqual(exported.shape, pixels.shape)
            with Image.open(target) as image:
                self.assertNotIn(274, image.getexif())
            with self.assertRaises(FileExistsError):
                save_image(source, pixels, metadata)

    def test_transparent_input_composites_white(self):
        with image_temp_dir() as temporary:
            path = Path(temporary) / "transparent.png"
            Image.new("RGBA", (4, 7), (200, 10, 10, 0)).save(path)
            pixels, _ = load_image(path)
            self.assertTrue(np.all(pixels == 255))


if __name__ == "__main__":
    unittest.main()
