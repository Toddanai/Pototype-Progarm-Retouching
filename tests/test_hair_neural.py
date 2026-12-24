"""Model I/O, window coverage and compositing invariants independent of weights."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from portraitlab.hair_neural import HairInpainter, HairMatting


class HairNeuralTests(unittest.TestCase):
    def test_modnet_preprocessing_keeps_rgb_range_and_stride(self):
        rgb = np.zeros((177, 311, 3), np.uint8)
        rgb[:] = [255, 0, 128]
        tensor = HairMatting._preprocess(rgb)
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(tensor.shape[:2], (1, 3))
        self.assertEqual(tensor.shape[2] % 32, 0)
        self.assertEqual(tensor.shape[3] % 32, 0)
        self.assertLessEqual(max(tensor.shape[2:]), 1024)
        np.testing.assert_allclose(tensor[0, :, 10, 10], [1, -1, 128/127.5-1], atol=1e-6)

    def test_modnet_outputs_original_shape_cached_without_exposing_cache(self):
        matte = HairMatting(Path("unused"))
        def run(names, inputs):
            return [np.full((1, 1, *inputs["rgb"].shape[2:]), .6, np.float32)]
        session = SimpleNamespace(run=Mock(side_effect=run))
        matte._input_name, matte._output_name = "rgb", "alpha"
        rgb = np.full((500, 400, 3), 100, np.uint8)
        boxes = [(110, 160, 100, 120)]
        with patch.object(matte, "_load_session", return_value=session):
            alpha = matte.segment(rgb, boxes)
            original = alpha.copy()
            alpha[:] = 0
            again = matte.segment(rgb, boxes)
            np.testing.assert_array_equal(again, original)
            session.run.assert_called_once()
            changed = rgb.copy(); changed[0, 0, 0] += 1
            matte.segment(changed, boxes)
            self.assertEqual(session.run.call_count, 2)
        self.assertEqual(again.shape, rgb.shape[:2])
        self.assertEqual(again.dtype, np.float32)
        self.assertGreater(float(again.max()), .59)
        self.assertFalse(np.any(again[-1]))

    def test_modnet_rejects_invalid_outputs(self):
        for output in (np.zeros((1, 3, 32, 32)), np.full((1, 1, 32, 32), np.nan)):
            matte = HairMatting(Path("unused"))
            matte._input_name, matte._output_name = "rgb", "alpha"
            session = SimpleNamespace(run=lambda *args: [output])
            with patch.object(matte, "_load_session", return_value=session):
                with self.assertRaises(RuntimeError):
                    matte.segment(np.zeros((40, 40, 3), np.uint8))

    def test_lama_export_channel_order_and_output_range(self):
        painter = HairInpainter(Path("unused"))
        captured = {}
        def run(names, inputs):
            captured.update(inputs)
            output = np.empty((1, 3, 512, 512), np.float32)
            output[0, 0], output[0, 1], output[0, 2] = 31, 101, 231
            return [output]
        painter._output_name = "output"
        rgb = np.empty((512, 512, 3), np.uint8); rgb[:] = [250, 90, 10]
        with patch.object(painter, "_load_session", return_value=SimpleNamespace(run=run)):
            result = painter._infer(rgb, np.ones((512, 512), np.uint8))
        np.testing.assert_allclose(captured["image"][0, :, 0, 0], np.array([10, 90, 250])*.00392, atol=1e-6)
        self.assertEqual(captured["mask"].shape, (1, 1, 512, 512))
        np.testing.assert_array_equal(result[0, 0], [231, 101, 31])

    def test_lama_windows_cover_edges_and_long_selections_without_warp(self):
        painter = HairInpainter(Path("unused"))
        rgb = np.random.default_rng(100).integers(0, 256, (510, 1100, 3), dtype=np.uint8)
        before = rgb.copy()
        mask = np.zeros(rgb.shape[:2], np.float32)
        mask[0:3, 0:1099] = 1
        mask[508:510, 1098:1100] = 1
        def infer(pixels, hole):
            self.assertEqual(pixels.shape, (512, 512, 3))
            self.assertEqual(hole.shape, (512, 512))
            return np.full_like(pixels, 120, dtype=np.float32)
        with patch.object(painter, "_infer", side_effect=infer) as model:
            result = painter.repair(rgb, mask)
            calls = model.call_count
            self.assertGreater(calls, 1)
            half = painter.repair(rgb, mask, 50)
            self.assertEqual(model.call_count, calls)
        np.testing.assert_array_equal(result[mask > 0], 120)
        np.testing.assert_array_equal(result[mask == 0], rgb[mask == 0])
        np.testing.assert_array_equal(rgb, before)
        np.testing.assert_allclose(half[mask > 0], (rgb[mask > 0].astype(float)+120)/2, atol=.5)

    def test_lama_cache_uses_image_and_mask_but_not_strength(self):
        painter = HairInpainter(Path("unused"))
        rgb = np.full((60, 80, 3), 20, np.uint8)
        mask = np.zeros((60, 80), np.float32); mask[20:25, 30:40] = 1
        with patch.object(painter, "_infer", return_value=np.full((512, 512, 3), 80, np.float32)) as model:
            first = painter.repair(rgb, mask, 30)
            first[:] = 0
            again = painter.repair(rgb, mask, 100)
            self.assertEqual(model.call_count, 1)
            self.assertTrue(np.all(again[mask > 0] == 80))
            altered = rgb.copy(); altered[0, 0, 0] += 1
            painter.repair(altered, mask)
            self.assertEqual(model.call_count, 2)
            mask[21, 29] = 1
            painter.repair(altered, mask)
            self.assertEqual(model.call_count, 3)

    def test_lama_neutral_empty_and_all_masks_do_not_load_model(self):
        painter = HairInpainter(Path("unused"))
        rgb = np.full((25, 33, 3), 70, np.uint8)
        mask = np.zeros((25, 33), np.float32); mask[8, 10] = 1
        with patch.object(painter, "_load_session", side_effect=AssertionError("must not load")):
            for selection, strength in ((mask, 0), (mask*0, 100), (np.ones_like(mask), 100)):
                result = painter.repair(rgb, selection, strength)
                np.testing.assert_array_equal(result, rgb)
                self.assertFalse(np.shares_memory(result, rgb))

    def test_lama_soft_alpha_and_input_validation(self):
        painter = HairInpainter(Path("unused"))
        rgb = np.full((25, 33, 3), 40, np.uint8)
        mask = np.zeros((25, 33), np.float32); mask[8, 10] = .25
        with patch.object(painter, "_infer", return_value=np.full((512, 512, 3), 120, np.float32)):
            result = painter.repair(rgb, mask, 50)
            np.testing.assert_array_equal(result[8, 10], 50)
        for bad in (float("nan"), -1, 101):
            with self.assertRaises(ValueError): painter.repair(rgb, mask, bad)
        with self.assertRaises(ValueError): painter.repair(rgb, np.full_like(mask, np.nan))

    def test_context_excludes_foreground_but_only_removal_pixels_are_changed(self):
        painter = HairInpainter(Path("unused"))
        rgb = np.random.default_rng(7).integers(0, 256, (100, 150, 3), np.uint8)
        selection = np.zeros((100, 150), np.float32); selection[20:22, 40:60] = 1
        context = np.zeros_like(selection); context[22:95, 10:140] = 1
        def generate(pixels, hole):
            self.assertGreater(np.count_nonzero(hole), np.count_nonzero(selection))
            return np.full((512, 512, 3), 190, np.float32)
        with patch.object(painter, "_infer", side_effect=generate), patch.object(painter, "_smooth_background", return_value=None):
            result = painter.repair(rgb, selection, context_mask=context)
        np.testing.assert_array_equal(result[selection == 0], rgb[selection == 0])
        self.assertTrue(np.any(result[selection > 0] != rgb[selection > 0]))

    def test_smooth_background_recovers_gradient_and_rejects_texture(self):
        yy, xx = np.indices((512, 512), dtype=np.float32)
        base = 70+xx*.12+yy*.05
        rgb = np.stack((base, base+12, base+23), axis=2).astype(np.uint8)
        expected = rgb.copy()
        hole = np.zeros((512, 512), np.uint8); hole[200:450, 120:420] = 1
        rgb[hole > 0] = 20
        generated = HairInpainter._smooth_background(rgb, hole)
        self.assertIsNotNone(generated)
        np.testing.assert_allclose(generated[hole > 0], expected[hole > 0], atol=1)
        texture = np.random.default_rng(3).integers(0, 256, rgb.shape, np.uint8)
        self.assertIsNone(HairInpainter._smooth_background(texture, hole))
        self.assertIsNone(HairInpainter._smooth_background(rgb, np.ones_like(hole)))

    def test_background_color_guard_rejects_generated_green_halo(self):
        rgb = np.full((128, 128, 3), [210, 215, 220], np.uint8)
        hole = np.zeros((128, 128), np.uint8); hole[40:110, 20:105] = 1
        rgb[hole > 0] = [30, 20, 10]
        generated = np.full((128, 128, 3), [120, 165, 130], np.float32)
        result = HairInpainter._background_color_guard(generated, rgb, hole)
        np.testing.assert_allclose(result[hole > 0], np.broadcast_to([210, 215, 220], result[hole > 0].shape), atol=.01)


if __name__ == "__main__":
    unittest.main()
