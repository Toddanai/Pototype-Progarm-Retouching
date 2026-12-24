"""A detected thin strand must not survive through an internal mask feather."""
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from portraitlab.hair_outer import _soften
from portraitlab.hair_neural import HairInpainter
from portraitlab.hair_safety import composite_hair


class HairRemovalOpacityTests(unittest.TestCase):
    def test_one_pixel_strand_removes_fully_and_slider_keeps_intentional_blend(self):
        background = np.full((90, 120, 3), 200, np.uint8)
        source = background.copy()
        source[15:75, 60] = 50
        detected = np.zeros(source.shape[:2], np.uint8)
        detected[15:75, 60] = 1
        guard = np.zeros(detected.shape, bool)
        mask = _soften(detected, guard)
        painter = HairInpainter(Path('unused'))
        with patch.object(painter, '_reconstruct', return_value=background) as repair:
            neutral = painter.repair(source, mask, 0)
            repair.assert_not_called()
            full = painter.repair(source, mask, 100)
            half = painter.repair(source, mask, 50)
            repair.assert_called_once()
        np.testing.assert_array_equal(neutral, source)
        np.testing.assert_array_equal(full, background)
        np.testing.assert_array_equal(half[detected != 0], 125)
        np.testing.assert_array_equal(half[detected == 0], source[detected == 0])

    def test_opacity_never_expands_support_or_overrides_subject(self):
        selected = np.zeros((100, 130), np.uint8)
        selected[10:90, 60] = 1
        selected[40:65, 60:80] = 1
        guard = np.zeros(selected.shape, bool)
        guard[50:90, 62:90] = True
        mask = _soften(selected, guard)
        np.testing.assert_array_equal(mask > 0, (selected != 0) & ~guard)
        self.assertEqual(mask.dtype, np.float32)
        np.testing.assert_array_equal(mask[mask > 0], 1)
        source = np.full((*selected.shape, 3), 70, np.uint8)
        malicious = np.full_like(source, 210)
        result = composite_hair(source, malicious, mask, guard)
        np.testing.assert_array_equal(result[guard], source[guard])
        np.testing.assert_array_equal(result[selected == 0], source[selected == 0])


if __name__ == '__main__':
    unittest.main()
