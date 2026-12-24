import unittest

import cv2
import numpy as np

from portraitlab.hair_auto import AutoHairDetector, cleanup_auto_hair


class AutomaticHairTests(unittest.TestCase):
    def portrait(self, light=False, scale=1):
        height, width = 420*scale, 360*scale
        rgb = np.empty((height, width, 3), np.uint8)
        rgb[:] = (35, 48, 65) if light else (208, 221, 235)
        # A multicolor distant background object and a colored lower garment.
        rgb[:, :30*scale] = (95, 160, 220)
        rgb[335*scale:] = (130, 45, 90)
        probability = np.zeros((height, width), np.float32)
        hair_color = (225, 220, 205) if light else (27, 22, 20)
        cv2.ellipse(rgb, (180*scale, 132*scale), (62*scale, 58*scale),
                    0, 0, 360, hair_color, -1)
        cv2.ellipse(probability, (180*scale, 132*scale), (62*scale, 58*scale),
                    0, 0, 360, .95, -1)
        skin = np.zeros((height, width), np.float32)
        cv2.ellipse(skin, (180*scale, 202*scale), (48*scale, 65*scale),
                    0, 0, 360, 1, -1)
        rgb[skin > 0] = (210, 160, 130)
        # Thin stray starts at the semantic crown and bends into background.
        points = np.array([[164, 81], [150, 62], [130, 51], [111, 50]], np.int32)*scale
        cv2.polylines(rgb, [points], False, hair_color, max(1, 2*scale), cv2.LINE_AA)
        faces = [(132*scale, 145*scale, 96*scale, 124*scale)]
        return rgb, probability, faces, skin

    def test_dark_and_bright_flyaways_selected_without_paint(self):
        for light in (False, True):
            rgb, hair, faces, skin = self.portrait(light)
            source, original_hair = rgb.copy(), hair.copy()
            selection = AutoHairDetector().select(rgb, hair, faces, skin)
            self.assertGreater(np.count_nonzero(selection[45:75, 100:160]), 15)
            self.assertFalse(np.any(selection[hair > .8]))
            self.assertFalse(np.any(selection[skin > .05]))
            self.assertFalse(np.any(selection[300:]))
            result = cleanup_auto_hair(rgb, selection, 100)
            background = np.array((35, 48, 65) if light else (208, 221, 235))
            where = selection[45:75, 100:160] > 0
            before = np.abs(rgb[45:75, 100:160][where].astype(float)-background).mean()
            after = np.abs(result[45:75, 100:160][where].astype(float)-background).mean()
            self.assertLess(after, before*.3)
            np.testing.assert_array_equal(result[selection == 0], rgb[selection == 0])
            np.testing.assert_array_equal(rgb, source)
            np.testing.assert_array_equal(hair, original_hair)

    def test_main_hair_texture_ponytail_face_and_distant_lines_preserved(self):
        rgb, hair, faces, skin = self.portrait()
        # A thick attached ponytail is a hairstyle component, not a flyaway.
        cv2.rectangle(rgb, (226, 120), (249, 315), (27, 22, 20), -1)
        cv2.rectangle(hair, (226, 120), (249, 315), .95, -1)
        for x in range(140, 220, 4):
            cv2.line(rgb, (x, 100), (x+8, 140), (85, 75, 65), 1)
        cv2.line(rgb, (40, 40), (70, 95), (25, 25, 25), 2)
        cv2.line(rgb, (156, 172), (196, 183), (20, 20, 20), 2)
        selection = AutoHairDetector().select(rgb, hair, faces, skin)
        self.assertFalse(np.any(selection[hair > .8]))
        self.assertFalse(np.any(selection[35:100, 35:75]))
        self.assertFalse(np.any(selection[skin > 0]))

    def test_no_semantic_hair_or_no_face_gives_empty_selection(self):
        rgb, hair, faces, skin = self.portrait()
        for probability, boxes in ((hair, ()), (np.zeros_like(hair), faces)):
            self.assertFalse(np.any(AutoHairDetector().select(rgb, probability, boxes, skin)))

    def test_other_substantial_hair_component_is_protected(self):
        rgb, hair, faces, skin = self.portrait()
        other = np.zeros(hair.shape, np.uint8)
        cv2.ellipse(other, (103, 113), (12, 23), 0, 0, 360, 1, -1)
        hair[other != 0] = .95
        rgb[other != 0] = (27, 22, 20)
        for y in range(94, 132, 5):
            cv2.line(rgb, (94, y), (111, y), (95, 84, 75), 1)
        selection = AutoHairDetector().select(rgb, hair, faces, skin)
        self.assertFalse(np.any(selection[other != 0]))
        self.assertTrue(np.any(selection[45:75, 100:160]))

    def test_broad_unparsed_hair_clump_is_protected(self):
        rgb, hair, faces, skin = self.portrait()
        clump = np.zeros(hair.shape, np.uint8)
        cv2.ellipse(clump, (107, 112), (16, 25), 0, 0, 360, 1, -1)
        rgb[clump != 0] = (27, 22, 20)
        for y in range(94, 132, 6):
            line = np.zeros_like(clump)
            cv2.line(line, (94, y), (120, y+3), 1, 1)
            rgb[(line != 0) & (clump != 0)] = (70, 60, 52)
        selection = AutoHairDetector().select(rgb, hair, faces, skin)
        interior = cv2.erode(clump, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        self.assertFalse(np.any(selection[interior != 0]))

    def test_strength_is_blend_zero_identity_and_noncontiguous_input_supported(self):
        rgb, hair, faces, skin = self.portrait()
        mask = AutoHairDetector().select(rgb, hair, faces, skin)
        zero = cleanup_auto_hair(rgb, mask, 0)
        full = cleanup_auto_hair(rgb, mask, 100)
        half = cleanup_auto_hair(rgb, mask, 50)
        np.testing.assert_array_equal(zero, rgb)
        self.assertFalse(np.shares_memory(zero, rgb))
        np.testing.assert_allclose(half.astype(float), (rgb.astype(float)+full)/2, atol=1)
        np.testing.assert_array_equal(half[mask == 0], rgb[mask == 0])
        reverse = cleanup_auto_hair(rgb[:, ::-1], mask[:, ::-1], 50)
        self.assertEqual(reverse.shape, rgb.shape)
        np.testing.assert_array_equal(reverse[mask[:, ::-1] == 0], rgb[:, ::-1][mask[:, ::-1] == 0])

    def test_scaled_portrait_keeps_same_regions_and_removes_strand(self):
        rgb, hair, faces, skin = self.portrait(scale=2)
        mask = AutoHairDetector().select(rgb, hair, faces, skin)
        small_rgb, small_hair, small_faces, small_skin = self.portrait()
        small_mask = AutoHairDetector().select(small_rgb, small_hair, small_faces, small_skin)
        self.assertGreater(np.count_nonzero(mask[90:150, 200:320]), 50)
        reduced = cv2.resize(mask, (360, 420), interpolation=cv2.INTER_AREA)
        intersection = np.count_nonzero((reduced > .1) & (small_mask > .1))
        union = np.count_nonzero((reduced > .1) | (small_mask > .1))
        self.assertGreater(intersection/max(1, union), .55)
        self.assertFalse(np.any(mask[skin > .05]))

    def test_validation_and_fully_masked_image_guard(self):
        rgb, hair, faces, skin = self.portrait()
        detector = AutoHairDetector()
        for mask in (np.zeros((2, 3)), np.full_like(hair, np.nan), np.full_like(hair, 2)):
            with self.assertRaises(ValueError):
                detector.select(rgb, mask, faces)
        with self.assertRaises(ValueError):
            detector.select(rgb, hair, [(0, float('nan'), 80, 90)])
        with self.assertRaises(ValueError):
            cleanup_auto_hair(rgb, hair, float('nan'))
        np.testing.assert_array_equal(cleanup_auto_hair(rgb, np.ones_like(hair)), rgb)


if __name__ == '__main__':
    unittest.main()
