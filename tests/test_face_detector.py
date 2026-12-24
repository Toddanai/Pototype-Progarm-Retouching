"""YuNet retry behavior without changing detection confidence or Haar fallback."""
import unittest
from unittest.mock import patch
from pathlib import Path
import shutil
import tempfile

import numpy as np

from portraitlab import engine


def face_output(*boxes):
    output = np.zeros((len(boxes), 15), np.float32)
    if boxes:
        output[:, :4] = boxes
        output[:, -1] = .95
    return output


class FakeYuNet:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.sizes = []
        self.images = []

    def setInputSize(self, size):
        self.sizes.append(size)

    def detect(self, bgr):
        self.images.append(bgr.copy())
        return 1, self.outputs.pop(0)


class FaceDetectorTests(unittest.TestCase):
    def run_yunet(self, rgb, outputs):
        detector = FakeYuNet(outputs)
        with patch.object(engine.Path, "is_file", return_value=True), patch.object(engine, "_yunet_detector", return_value=detector):
            result = engine.detect_skin_mask(rgb)
        return result, detector

    def test_empty_first_result_retries_and_uses_retry_coordinate_scale(self):
        rgb = np.full((1600, 1200, 3), [20, 100, 200], np.uint8)
        (mask, boxes), detector = self.run_yunet(rgb, [None, face_output((80, 160, 160, 240))])
        self.assertEqual(detector.sizes, [(1050, 1400), (600, 800)])
        self.assertEqual(boxes, [(160, 320, 320, 480)])
        self.assertGreater(float(mask[600, 320]), 0)
        self.assertEqual(mask.shape, (1600, 1200))
        np.testing.assert_array_equal(detector.images[1][20, 20], [200, 100, 20])
        np.testing.assert_array_equal(rgb[20, 20], [20, 100, 200])

    def test_successful_first_result_is_never_retried_or_replaced(self):
        rgb = np.zeros((1600, 1200, 3), np.uint8)
        (_, boxes), detector = self.run_yunet(rgb, [face_output((140, 280, 210, 350))])
        self.assertEqual(len(detector.images), 1)
        self.assertEqual(boxes, [(160, 320, 240, 400)])

    def test_small_image_is_not_upscaled_or_retried(self):
        rgb = np.zeros((600, 450, 3), np.uint8)
        (mask, boxes), detector = self.run_yunet(rgb, [None])
        self.assertEqual(detector.sizes, [(450, 600)])
        self.assertEqual(boxes, [])
        self.assertTrue(np.all(mask == 0))

    def test_empty_array_retries_once_and_second_miss_leaves_zero_mask(self):
        rgb = np.zeros((1000, 800, 3), np.uint8)
        (mask, boxes), detector = self.run_yunet(rgb, [face_output(), None])
        self.assertEqual(detector.sizes, [(800, 1000), (640, 800)])
        self.assertEqual(boxes, [])
        self.assertTrue(np.all(mask == 0))

    def test_yunet_factory_preserves_original_score_and_nms_thresholds(self):
        engine._yunet_detector.cache_clear()
        try:
            with patch.object(engine.cv2, "FaceDetectorYN_create") as factory, patch.object(engine.Path, "read_bytes", return_value=b"onnx weights"):
                engine._yunet_detector("mock_detector.onnx")
                args = factory.call_args.args
                self.assertEqual(args[0], "onnx")
                np.testing.assert_array_equal(args[1], np.frombuffer(b"onnx weights", np.uint8))
                self.assertEqual(args[2].size, 0)
                self.assertEqual(args[3:], ((320, 320), .85, .3, 5000))
        finally:
            engine._yunet_detector.cache_clear()

    def test_haar_path_keeps_original_single_pass_parameters(self):
        rgb = np.zeros((1600, 1200, 3), np.uint8)
        class FakeCascade:
            def detectMultiScale(self, gray, **kwargs):
                self.shape, self.kwargs = gray.shape, kwargs
                return np.array([[140, 280, 210, 350]])
        cascade = FakeCascade()
        with patch.object(engine.Path, "is_file", return_value=False), patch.object(engine, "_face_detector", return_value=cascade):
            _, boxes = engine.detect_skin_mask(rgb)
        self.assertEqual(boxes, [(160, 320, 240, 400)])
        self.assertEqual(cascade.shape, (1400, 1050))
        self.assertEqual(cascade.kwargs, {"scaleFactor": 1.12, "minNeighbors": 6, "minSize": (37, 37)})

    def test_actual_yunet_loads_and_runs_from_thai_directory(self):
        model = Path(engine.__file__).resolve().parents[1] / "models/face_detector.onnx"
        if not model.is_file():
            self.skipTest("Bundled YuNet weights are not installed")
        parent = Path(__file__).resolve().parents[3] / "work/unicode-detector-tests"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="โมเดล ไทย (ทดสอบ) ", dir=parent) as folder:
            target = Path(folder) / "ตรวจใบหน้า.onnx"
            shutil.copyfile(model, target)
            engine._yunet_detector.cache_clear()
            try:
                detector = engine._yunet_detector(str(target))
                detector.setInputSize((320, 320))
                _, faces = detector.detect(np.zeros((320, 320, 3), np.uint8))
                self.assertTrue(faces is None or len(faces) == 0)
            finally:
                engine._yunet_detector.cache_clear()


if __name__ == "__main__":
    unittest.main()
