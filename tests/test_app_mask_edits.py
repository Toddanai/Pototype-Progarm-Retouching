"""Selection edits stay with their photo and survive preview/export scaling."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog
from portraitlab.app import MainWindow
from portraitlab.engine import RetouchSettings
from portraitlab.mask_tools import MaskStroke


class AppMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = Path(__file__).resolve().parents[3] / "work" / "mask-ui-tests"
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.folder = Path(self.temp.name)
        self.a, self.b = self.folder / "a.png", self.folder / "b.png"
        Image.new("RGB", (240, 320), (95, 95, 95)).save(self.a)
        Image.new("RGB", (240, 320), (160, 160, 160)).save(self.b)
        self.window = MainWindow()
        self.window.error = Mock()
        self.window.queue_preview = Mock()
        self.window.show()
        self.window.open_paths([str(self.a), str(self.b)])
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.window.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def test_mouse_drag_commits_one_stroke_and_undo_clears_it(self):
        w = self.window
        w.mask_modes.button(1).click()
        rect = w.canvas.image_rect()
        start = QPoint(round(rect.center().x()), round(rect.center().y()))
        end = QPoint(start.x() + 24, start.y() + 25)
        QTest.mousePress(w.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
        QTest.mouseMove(w.canvas, end)
        QTest.mouseRelease(w.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
        self.assertEqual(len(w.current_strokes()), 1)
        self.assertFalse(w.current_strokes()[0].erase)
        self.assertTrue(w.mask_box.isChecked())
        w.undo_mask()
        self.assertFalse(w.current_strokes())
        self.assertFalse(w.canvas.pending_strokes)

    def test_edits_are_photo_specific_and_reset_restores_ai_selection(self):
        w = self.window
        stroke = MaskStroke(((.5, .5),), .08)
        w.commit_mask_stroke(stroke)
        w.file_list.setCurrentRow(1)
        self.assertFalse(w.current_strokes())
        w.file_list.setCurrentRow(0)
        self.assertEqual(w.current_strokes(), (stroke,))
        w.reset_settings()
        self.assertFalse(w.current_strokes())
        self.assertEqual(w.canvas.brush_mode, "pan")

    def test_batch_uses_each_photos_edits_without_copying_them(self):
        w = self.window
        w.commit_mask_stroke(MaskStroke(((.5, .5),), .08))
        seen = []
        def render(rgb, settings, use_ai, strokes=()):
            seen.append((int(rgb[0, 0, 0]), len(strokes)))
            return rgb.copy(), np.zeros(rgb.shape[:2], np.float32), []
        w.render = render
        w.submit = lambda fn, done, failed: done(fn(lambda *args: None))
        destination = self.folder / "batch"
        destination.mkdir()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(destination)):
            w.export_batch()
        self.assertEqual(seen, [(95, 1), (160, 0)])
        self.assertEqual(len(list(destination.glob("*.jpg"))), 2)
        w.error.assert_not_called()

    def test_render_brush_matches_preview_and_full_and_protects_background(self):
        w = self.window
        w.segmenter.segment = lambda image: np.zeros(image.shape[:2], np.float32)
        full = np.full((640, 480, 3), 125, np.uint8)
        preview = np.full((160, 120, 3), 125, np.uint8)
        strokes = (MaskStroke(((.3, .3), (.6, .6)), .07),)
        settings = RetouchSettings(skin_light=60)
        with patch("portraitlab.app.detect_skin_mask", side_effect=lambda image: (np.zeros(image.shape[:2], np.float32), [])):
            output, mask, _ = w.render(full, settings, False, strokes)
            small, _, _ = w.render(preview, settings, False, strokes)
        np.testing.assert_array_equal(output[mask == 0], full[mask == 0])
        self.assertTrue(np.any(output[mask > .8] > full[mask > .8]))
        reduced = cv2.resize(output, (120, 160), interpolation=cv2.INTER_AREA)
        self.assertLess(float(np.abs(small.astype(float) - reduced.astype(float)).mean()), .05)

    def test_brush_coordinates_follow_zoom_and_pan(self):
        canvas = self.window.canvas
        canvas.zoom = 2.1
        canvas.pan = [14., -19.]
        rect = canvas.image_rect()
        position = QPointF(rect.left() + rect.width() * .27, rect.top() + rect.height() * .63)
        normalized = canvas.normalized_point(position)
        self.assertAlmostEqual(normalized[0], .27)
        self.assertAlmostEqual(normalized[1], .63)

    def test_export_locks_brush_without_showing_discarded_strokes(self):
        w = self.window
        w.mask_modes.button(1).click()
        w.begin_export()
        rect = w.canvas.image_rect()
        center = QPoint(round(rect.center().x()), round(rect.center().y()))
        QTest.mouseClick(w.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center)
        self.assertFalse(w.canvas.isEnabled())
        self.assertFalse(w.canvas.pending_strokes)
        self.assertFalse(w.current_strokes())
        w.finish_export({"paths": [], "errors": []})
        self.assertTrue(w.canvas.isEnabled())

    def test_batch_rejects_stale_mask_when_source_was_replaced(self):
        w = self.window
        w.commit_mask_stroke(MaskStroke(((.5, .5),), .08))
        Image.new("RGB", (300, 250), (25, 25, 25)).save(self.a)
        w.render = lambda rgb, settings, use_ai, strokes=(): (rgb.copy(), np.zeros(rgb.shape[:2], np.float32), [])
        w.submit = lambda fn, done, failed: done(fn(lambda *args: None))
        destination = self.folder / "stale-batch"
        destination.mkdir()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(destination)):
            w.export_batch()
        self.assertFalse((destination / "a_retouched.jpg").exists())
        self.assertTrue((destination / "b_retouched.jpg").exists())
        w.error.assert_called_once()
