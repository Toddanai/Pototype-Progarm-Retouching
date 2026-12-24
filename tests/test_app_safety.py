"""Regression tests for original-file safety and asynchronous preview changes."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication

from portraitlab.app import MainWindow


class AppSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])

    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / "work" / "portraitlab-app-tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.folder = Path(self.temporary.name)
        self.source = self.folder / "original.png"
        self.second = self.folder / "second.png"
        self.corrupt = self.folder / "corrupt.jpg"
        self.pixels = np.full((37, 53, 3), (170, 110, 80), np.uint8)
        self.second_pixels = np.full((41, 59, 3), (70, 130, 190), np.uint8)
        Image.fromarray(self.pixels).save(self.source)
        Image.fromarray(self.second_pixels).save(self.second)
        self.corrupt.write_bytes(b"This is not a JPEG photograph")
        self.original_bytes = self.source.read_bytes()
        self.window = MainWindow()
        self.window.error = Mock()
        # Capture jobs, allowing deterministic completions without real AI or
        # a thread/event race. The production generation checks still execute.
        self.tasks = []
        self.window.submit = Mock(side_effect=lambda task, done, failed: self.tasks.append((task, done, failed)))

    def tearDown(self):
        self.window.timer.stop()
        self.window.pending_preview = False
        self.window.close()
        self.window.deleteLater()
        self.qt_app.processEvents()
        self.temporary.cleanup()

    def open_source(self):
        self.window.open_paths([str(self.source)])
        self.window.timer.stop()
        self.assertEqual(self.window.source, self.source.resolve())

    def test_corrupt_new_image_clears_old_source_and_discards_its_preview(self):
        self.open_source()
        self.window.start_preview()
        old_completion = self.tasks[-1][1]
        self.window.open_paths([str(self.corrupt)])
        self.assertIsNone(self.window.source)
        self.assertIsNone(self.window.original)
        self.assertIsNone(self.window.preview)
        self.assertIsNone(self.window.rendered)
        self.assertEqual(self.window.metadata, {})
        self.assertIsNone(self.window.canvas.before)
        self.assertFalse(self.window.export_btn.isEnabled())
        self.assertFalse(self.window.timer.isActive())
        self.window.error.assert_called_once()
        # Completing an already-running job must not resurrect the old image.
        old_completion((self.pixels.copy(), np.zeros(self.pixels.shape[:2], np.float32), []))
        self.assertIsNone(self.window.canvas.before)
        self.assertIsNone(self.window.rendered)
        with patch("portraitlab.app.QFileDialog.getSaveFileName") as dialog:
            self.window.export_current()
            dialog.assert_not_called()
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_export_guards_loaded_source_even_when_library_changes(self):
        self.open_source()
        self.window.paths = [self.corrupt.resolve()]
        with patch("portraitlab.app.QFileDialog.getSaveFileName", return_value=(str(self.source), "PNG (*.png)")):
            self.window.export_current()
        self.window.error.assert_called_once()
        self.window.submit.assert_not_called()
        self.assertFalse(self.window.exporting)
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_export_guards_metadata_source_independently(self):
        self.open_source()
        self.window.paths = [self.second.resolve()]
        self.window.source = self.second.resolve()
        # A stale/inconsistent library must still not bypass metadata protection.
        with patch("portraitlab.app.QFileDialog.getSaveFileName", return_value=(str(self.source), "PNG (*.png)")):
            self.window.export_current()
        self.window.error.assert_called_once()
        self.window.submit.assert_not_called()
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_preset_cannot_replace_photograph(self):
        self.open_source()
        with patch("portraitlab.app.QFileDialog.getSaveFileName", return_value=(str(self.source), "พรีเซ็ต (*.json)")):
            self.window.save_preset()
        self.window.error.assert_called_once()
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_preset_can_roundtrip_settings_to_a_separate_json(self):
        self.open_source()
        destination = self.folder / "natural.json"
        self.window.set_settings({"skin_smooth": 31, "exposure": .34, "warmth": -12})
        self.window.timer.stop()
        expected = self.window.settings()
        with patch("portraitlab.app.QFileDialog.getSaveFileName", return_value=(str(destination), "พรีเซ็ต (*.json)")):
            self.window.save_preset()
        self.assertEqual(json.loads(destination.read_text(encoding="utf-8"))["settings"]["skin_smooth"], 31)
        self.window.reset_settings()
        with patch("portraitlab.app.QFileDialog.getOpenFileName", return_value=(str(destination), "พรีเซ็ต (*.json)")):
            self.window.load_preset()
        self.window.timer.stop()
        self.assertEqual(self.window.settings(), expected)
        self.window.error.assert_not_called()
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_only_latest_selected_image_preview_can_be_displayed(self):
        self.open_source()
        self.window.start_preview()
        old_completion = self.tasks[-1][1]
        self.window.open_paths([str(self.second)])
        self.window.timer.stop()
        old_completion((self.pixels.copy(), np.zeros(self.pixels.shape[:2], np.float32), []))
        self.window.timer.stop()
        self.assertIsNone(self.window.rendered)
        np.testing.assert_array_equal(self.window.preview, self.second_pixels)
        self.assertEqual(self.window.canvas.before.width(), self.second_pixels.shape[1])
        self.assertEqual(self.window.canvas.before.height(), self.second_pixels.shape[0])
        self.window.start_preview()
        latest_completion = self.tasks[-1][1]
        edited = np.clip(self.second_pixels.astype(np.int16) + 12, 0, 255).astype(np.uint8)
        latest_completion((edited, np.zeros(edited.shape[:2], np.float32), []))
        np.testing.assert_array_equal(self.window.rendered, edited)
        self.assertFalse(self.window.preview_busy)
        self.window.error.assert_not_called()


if __name__ == "__main__":
    unittest.main()
