"""Automatic hair repair works without brushes and survives app job boundaries."""
import json
import os
from dataclasses import asdict
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication, QFileDialog

from portraitlab.app import MainWindow, RenderResult
from portraitlab.engine import RetouchSettings
from portraitlab.hair_tools import HairSettings
from portraitlab.mask_tools import MaskStroke
from portraitlab.hair_outer import HairAnalysis


class AppAutomaticHairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])

    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / "work" / "hair-auto-ui-tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.folder = Path(self.temporary.name)
        self.a, self.b = self.folder / "a.png", self.folder / "b.png"
        Image.new("RGB", (240, 320), (95, 95, 95)).save(self.a)
        Image.new("RGB", (480, 640), (160, 160, 160)).save(self.b)
        self.hair_segmenter = SimpleNamespace(available=True, segment=Mock(side_effect=self.hair_probability))
        with patch("portraitlab.app.HairSegmenter", return_value=self.hair_segmenter), \
             patch("portraitlab.app.HairMatting", return_value=SimpleNamespace(available=True, segment=Mock(side_effect=lambda rgb,*a,**k: np.zeros(rgb.shape[:2],np.float32)))), \
             patch("portraitlab.app.DetailedHairMatting", return_value=SimpleNamespace(available=False)), \
             patch("portraitlab.app.HairInpainter", return_value=SimpleNamespace(available=False)):
            self.window = MainWindow()
        self.window.error = Mock()
        self.window.queue_preview = Mock()
        self.window.segmenter = SimpleNamespace(available=True, segment=lambda rgb, *args, **kwargs: np.zeros(rgb.shape[:2], np.float32))
        self.window.matte_hair_detector = SimpleNamespace(analyze=Mock(side_effect=self.controlled_analysis))
        self.detect_patch = patch("portraitlab.app.detect_skin_mask", side_effect=lambda rgb: (np.zeros(rgb.shape[:2], np.float32), []))
        self.detect_patch.start()
        self.window.show()
        self.window.open_paths([str(self.a), str(self.b)])
        self.qt_app.processEvents()

    @staticmethod
    def hair_probability(rgb, *args, **kwargs):
        probability = np.zeros(rgb.shape[:2], np.float32)
        probability[:rgb.shape[0] // 2, rgb.shape[1] // 4:3 * rgb.shape[1] // 4] = .9
        return probability

    @staticmethod
    def removal_selection(rgb, *args, **kwargs):
        selection = np.zeros(rgb.shape[:2], np.float32)
        x = rgb.shape[1] // 2
        selection[rgb.shape[0] // 4:3 * rgb.shape[0] // 4 + 1, x - 2:x + 3] = 1
        return selection

    @classmethod
    def controlled_analysis(cls,rgb,*args,**kwargs):
        # A controlled empty exclusion lets these tests isolate UI/job state;
        # real subject protection is tested in test_hair_subject.py.
        shape=rgb.shape[:2]
        return HairAnalysis(cls.removal_selection(rgb),np.zeros(shape,bool),np.ones(shape,np.uint8),np.zeros(shape,np.uint8))

    def tearDown(self):
        self.detect_patch.stop()
        self.window.timer.stop()
        self.window.preview_busy = False
        self.window.pending_preview = False
        self.window.close()
        self.qt_app.processEvents()
        self.window.deleteLater()
        self.qt_app.processEvents()
        self.temporary.cleanup()

    def test_auto_slider_and_button_need_no_painted_hair_selection(self):
        w = self.window
        self.assertEqual((w.hair_auto_strength.minimum(), w.hair_auto_strength.maximum()), (0, 100))
        self.assertEqual(w.hair_auto_strength.value(), 0)
        self.assertTrue(w.auto_hair_button.isEnabled())
        w.auto_hair_button.click()
        self.assertEqual(w.hair_auto_strength.value(), 100)
        self.assertFalse(w.current_hair_strokes())
        self.assertFalse(w.current_strokes())
        self.assertEqual(w.canvas.brush_mode, "pan")

    def test_automatic_menu_has_no_painted_hair_workflow(self):
        w=self.window
        self.assertFalse(hasattr(w,'hair_tabs'))
        self.assertFalse(hasattr(w,'hair_brush_tools'))
        w.auto_hair_button.click()
        self.assertEqual(w.hair_auto_strength.value(),100)
        self.assertEqual(w.canvas.brush_mode,'pan')

    def test_clear_hair_restores_automatic_strength_without_any_brush_stroke(self):
        w = self.window
        self.assertFalse(w.clear_hair_button.isEnabled())
        w.hair_auto_strength.setValue(83)
        self.assertFalse(w.current_hair_strokes())
        self.assertTrue(w.clear_hair_button.isEnabled())
        w.clear_hair_button.click()
        self.assertEqual(w.hair_auto_strength.value(), 0)
        self.assertFalse(w.current_hair_strokes())
        self.assertFalse(w.clear_hair_button.isEnabled())

    def test_auto_pipeline_segments_detects_and_repairs_without_brushes(self):
        w = self.window
        rgb = np.full((320, 400, 3), 218, np.uint8)
        cv2.line(rgb, (200, 80), (200, 240), (30, 30, 30), 1)
        original = rgb.copy()
        result, mask, boxes = w.render(rgb, RetouchSettings(), False, hair_auto_strength=100)
        self.assertEqual(boxes, [])
        self.assertFalse(np.any(mask))
        self.assertTrue(np.any(result != rgb))
        selection = self.removal_selection(rgb)
        np.testing.assert_array_equal(result[selection == 0], rgb[selection == 0])
        np.testing.assert_array_equal(rgb, original)
        self.hair_segmenter.segment.assert_called_once()
        w.matte_hair_detector.analyze.assert_called_once()
        self.assertFalse(w.current_hair_strokes())

    def test_zero_automatic_strength_is_exact_identity_without_hair_inference(self):
        w = self.window
        rgb = np.random.default_rng(48).integers(0, 256, (64, 80, 3), np.uint8)
        result, _, _ = w.render(rgb, RetouchSettings(), False, hair_auto_strength=0)
        np.testing.assert_array_equal(result, rgb)
        self.hair_segmenter.segment.assert_not_called()
        w.matte_hair_detector.analyze.assert_not_called()

    def test_detailed_route_uses_matting_context_and_neural_repair(self):
        w = self.window
        rgb = np.full((320, 400, 3), 218, np.uint8)
        alpha = np.zeros(rgb.shape[:2], np.float32); alpha[100:280, 120:280] = 1
        w.hair_matting = SimpleNamespace(available=True, segment=Mock(return_value=alpha))
        def repair(source, selection, strength, context_mask=None):
            self.assertIsNotNone(context_mask)
            self.assertGreater(np.count_nonzero(context_mask), np.count_nonzero(alpha))
            result = source.copy(); result[selection > 0] = 100
            return result
        w.hair_inpainter = SimpleNamespace(available=True, repair=Mock(side_effect=repair))
        def analyze(rgb,*args,**kwargs):
            value=self.controlled_analysis(rgb)
            value.context=cv2.dilate(alpha,np.ones((9,9),np.uint8))
            return value
        w.matte_hair_detector = SimpleNamespace(analyze=Mock(side_effect=analyze))
        result, _, _ = w.render(rgb, RetouchSettings(), False, hair_auto_strength=100)
        self.assertTrue(np.any(result != rgb))
        w.render(rgb, RetouchSettings(), False, hair_auto_strength=50)
        w.hair_matting.segment.assert_called_once()
        w.matte_hair_detector.analyze.assert_called_once()
        self.assertEqual(w.hair_inpainter.repair.call_count, 2)

    def test_legacy_painted_erasures_cannot_change_automatic_selection(self):
        w=self.window
        rgb=np.full((320,400,3),218,np.uint8)
        cv2.line(rgb,(200,80),(200,240),(30,30,30),1)
        painted=MaskStroke(((.5,.4),(.5,.6)),.025,erase=True)
        expected,_,_=w.render(rgb,RetouchSettings(),False,hair_auto_strength=100)
        actual,_,_=w.render(rgb,RetouchSettings(),False,hair_settings=HairSettings(100,16,'all',False),hair_strokes=(painted,),hair_auto_strength=100)
        np.testing.assert_array_equal(actual,expected)

    def test_strength_changes_reuse_selection_but_image_bytes_invalidate_cache(self):
        w = self.window
        rgb = np.full((320, 400, 3), 218, np.uint8)
        cv2.line(rgb, (200, 80), (200, 240), (30, 30, 30), 1)
        light, _, _ = w.render(rgb, RetouchSettings(), False, hair_auto_strength=25)
        strong, _, _ = w.render(rgb, RetouchSettings(), False, hair_auto_strength=75)
        self.hair_segmenter.segment.assert_called_once()
        w.matte_hair_detector.analyze.assert_called_once()
        self.assertGreater(int(strong[160, 200, 0]), int(light[160, 200, 0]))
        changed = rgb.copy()
        changed[0, 0, 0] += 1
        w.render(changed, RetouchSettings(), False, hair_auto_strength=75)
        self.assertEqual(self.hair_segmenter.segment.call_count, 2)
        self.assertEqual(w.matte_hair_detector.analyze.call_count, 2)

    def test_preview_snapshots_auto_strength_and_discards_obsolete_result(self):
        w = self.window
        # Restore the real generation invalidation; fake jobs control completion.
        w.queue_preview = MainWindow.queue_preview.__get__(w, MainWindow)
        jobs, seen = [], []
        w.submit = lambda task, done, failed: jobs.append((task, done, failed))

        def render(rgb, settings, use_ai, strokes=(), hair_settings=None, hair_strokes=(), hair_auto_strength=0):
            seen.append(hair_auto_strength)
            edited = np.minimum(rgb.astype(np.int16) + int(hair_auto_strength), 255).astype(np.uint8)
            return edited, np.zeros(rgb.shape[:2], np.float32), []

        w.render = render
        w.hair_auto_strength.setValue(71)
        w.timer.stop()
        w.start_preview()
        w.hair_auto_strength.setValue(29)
        w.timer.stop()
        task, done, _ = jobs[0]
        stale_result = task(lambda *args: None)
        self.assertEqual(seen, [71])
        done(stale_result)
        self.assertIsNone(w.rendered)
        w.timer.stop()
        w.start_preview()
        task, done, _ = jobs[1]
        done(task(lambda *args: None))
        self.assertEqual(seen, [71, 29])
        np.testing.assert_array_equal(w.rendered, np.full_like(w.preview, 124))
        self.assertFalse(w.preview_busy)

    def test_automatic_overlay_follows_current_layer_and_never_leaks_other_photo(self):
        w = self.window
        w.queue_preview = MainWindow.queue_preview.__get__(w, MainWindow)
        jobs = []
        w.submit = lambda task, done, failed: jobs.append((task, done, failed))
        w.hair_auto_strength.setValue(80)
        w.hair_box.setChecked(True)
        w.timer.stop()
        w.start_preview()
        old_rgb = w.preview.copy()
        old_mask = np.ones(old_rgb.shape[:2], np.float32)
        w.file_list.setCurrentRow(1)
        w.timer.stop()
        _, old_done, _ = jobs[0]
        old_done(RenderResult(old_rgb, old_mask, [], old_mask))
        w.timer.stop()
        self.assertIsNone(w.last_auto_hair_mask)
        self.assertIsNone(w.rendered)
        self.assertEqual(w.preview.shape, (640, 480, 3))
        w.start_preview()
        _, done, _ = jobs[1]
        skin = np.ones(w.preview.shape[:2], np.float32)
        auto_mask = self.removal_selection(w.preview)
        # Switching the displayed layer while the worker runs must prevail.
        w.mask_box.setChecked(True)
        done(RenderResult(w.preview.copy(), skin, [], auto_mask, np.zeros(auto_mask.shape,bool)))
        self.assertEqual(w.edit_layer, "skin")
        overlay = w.canvas.mask_preview.toImage()
        self.assertGreater(overlay.pixelColor(1, 1).alpha(), 0)
        w.hair_box.setChecked(True)
        self.assertEqual(w.edit_layer, "hair")
        overlay = w.canvas.mask_preview.toImage()
        self.assertEqual((overlay.height(), overlay.width()), auto_mask.shape)
        self.assertEqual(overlay.pixelColor(1, 1).alpha(), 0)
        center = overlay.pixelColor(overlay.width() // 2, overlay.height() // 2)
        self.assertGreater(center.alpha(), 0)
        np.testing.assert_allclose((center.red(), center.green(), center.blue()), (105, 175, 255), atol=1)

    def test_export_uses_full_resolution_and_frozen_auto_strength(self):
        w = self.window
        Image.new("RGB", (1600, 2400), (95, 95, 95)).save(self.a)
        w.select_photo(0)
        self.assertLess(max(w.preview.shape), max(w.original.shape))
        jobs, seen = [], []
        w.submit = lambda task, done, failed: jobs.append((task, done, failed))

        def render(rgb, settings, use_ai, strokes=(), hair_settings=None, hair_strokes=(), hair_auto_strength=0):
            seen.append((rgb.shape, hair_auto_strength, tuple(hair_strokes)))
            return rgb.copy(), np.zeros(rgb.shape[:2], np.float32), []

        w.render = render
        w.hair_auto_strength.setValue(63)
        destination = self.folder / "export.png"
        original_bytes = self.a.read_bytes()
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(destination), "PNG (*.png)")):
            w.export_current()
        w.hair_auto_strength.setValue(11)
        task, done, _ = jobs[0]
        done(task(lambda *args: None))
        self.assertEqual(seen, [((2400, 1600, 3), 63, ())])
        with Image.open(destination) as exported:
            self.assertEqual(exported.size, (1600, 2400))
        self.assertEqual(self.a.read_bytes(), original_bytes)
        w.error.assert_not_called()

    def test_batch_segments_each_photo_without_copying_first_photos_auto_mask(self):
        w = self.window
        w.hair_auto_strength.setValue(84)
        jobs = []
        w.submit = lambda task, done, failed: jobs.append((task, done, failed))
        destination = self.folder / "batch"
        destination.mkdir()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(destination)):
            w.export_batch()
        w.hair_auto_strength.setValue(0)
        task, done, _ = jobs[0]
        done(task(lambda *args: None))
        segmented = [call.args[0] for call in self.hair_segmenter.segment.call_args_list]
        selected = [call.args[0] for call in w.matte_hair_detector.analyze.call_args_list]
        self.assertEqual([rgb.shape for rgb in segmented], [(320, 240, 3), (640, 480, 3)])
        self.assertEqual([int(rgb[0, 0, 0]) for rgb in segmented], [95, 160])
        self.assertEqual([rgb.shape for rgb in selected], [(320, 240, 3), (640, 480, 3)])
        self.assertEqual(len(list(destination.glob("*.jpg"))), 2)
        w.error.assert_not_called()

    def test_old_presets_reset_automatic_strength_to_zero(self):
        w = self.window
        for version in (1, 2):
            with self.subTest(version=version):
                w.hair_auto_strength.setValue(92)
                data = {"version": version, "settings": asdict(RetouchSettings(skin_smooth=32)), "use_ai": False}
                if version == 2:
                    data["hair"] = asdict(HairSettings(52))
                destination = self.folder / f"old-v{version}.json"
                destination.write_text(json.dumps(data), encoding="utf-8")
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(destination), "JSON")):
                    w.load_preset()
                self.assertEqual(w.hair_auto_strength.value(), 0)
                self.assertEqual(w.settings().skin_smooth, 32)
        w.error.assert_not_called()

    def test_v3_preset_roundtrips_auto_strength_without_coordinates_or_photo_paths(self):
        w = self.window
        w.hair_auto_strength.setValue(67)
        destination = self.folder / "automatic-hair.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(destination), "JSON")):
            w.save_preset()
        data = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], 5)
        self.assertEqual(data["hair_auto_strength"], 67)
        self.assertNotIn("strokes", json.dumps(data))
        self.assertNotIn(str(self.a), json.dumps(data))
        w.reset_settings()
        self.assertEqual(w.hair_auto_strength.value(), 0)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(destination), "JSON")):
            w.load_preset()
        self.assertEqual(w.hair_auto_strength.value(), 67)
        self.assertFalse(w.current_hair_strokes())
        w.error.assert_not_called()


if __name__ == "__main__":
    unittest.main()
