import unittest
import cv2
import numpy as np
from portraitlab.hair_refine import MatteHairDetector


class MatteHairTests(unittest.TestCase):
    def portrait(self):
        rgb = np.full((420, 360, 3), (208, 221, 235), np.uint8)
        body = np.zeros((420, 360), np.uint8)
        cv2.ellipse(body, (180, 132), (62, 58), 0, 0, 360, 1, -1)
        rgb[body > 0] = [27, 22, 20]
        probability = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(np.float32)*.95
        alpha = body.astype(np.float32)
        points = np.array([[164, 81], [150, 62], [130, 51], [111, 50]], np.int32)
        cv2.polylines(rgb, [points], False, (27, 22, 20), 2, cv2.LINE_AA)
        cv2.polylines(alpha, [points], False, .35, 4)
        skin = np.zeros_like(alpha)
        cv2.ellipse(skin, (180, 202), (48, 65), 0, 0, 360, 1, -1)
        rgb[skin > 0] = (210, 160, 130)
        return rgb, probability, [(132, 145, 96, 124)], skin, alpha, body

    def test_matte_finds_complete_strand_beyond_coarse_parser_and_keeps_core(self):
        rgb, probability, boxes, skin, alpha, body = self.portrait()
        selected = MatteHairDetector().select(rgb, probability, boxes, skin, alpha)
        self.assertGreater(np.count_nonzero(selected[45:75, 110:155]), 40)
        self.assertFalse(np.any(selected[cv2.erode(body, np.ones((5, 5), np.uint8)) > 0]))
        self.assertFalse(np.any(selected[skin > .05]))
        self.assertFalse(np.any(selected[300:]))
        self.assertTrue(np.any((selected > 0) & (selected < 1)))

    def test_colored_clip_is_preserved_without_protecting_antialiased_hair(self):
        rgb, probability, boxes, skin, alpha, body = self.portrait()
        cv2.line(rgb, (179, 68), (190, 83), (250, 145, 210), 4)
        cv2.line(alpha, (179, 68), (190, 83), .45, 4)
        selected = MatteHairDetector().select(rgb, probability, boxes, skin, alpha)
        self.assertFalse(np.any(selected[70:78, 180:184]))
        self.assertGreater(np.count_nonzero(selected[45:65, 110:142]), 15)

    def test_no_face_or_no_foreground_and_invalid_matte(self):
        rgb, probability, boxes, skin, alpha, _ = self.portrait()
        detector = MatteHairDetector()
        self.assertFalse(np.any(detector.select(rgb, probability, (), skin, alpha)))
        self.assertFalse(np.any(detector.select(rgb, probability, boxes, skin, alpha*0)))
        with self.assertRaises(ValueError):
            detector.select(rgb, probability, boxes, skin, np.full_like(alpha, np.nan))


if __name__ == '__main__': unittest.main()
