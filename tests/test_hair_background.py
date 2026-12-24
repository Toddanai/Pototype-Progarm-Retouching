"""Known-background reconstruction and exclusion invariants for hair repair."""
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

from portraitlab.hair_background import continue_background
from portraitlab.hair_neural import HairInpainter


class HairBackgroundTests(unittest.TestCase):
    def test_three_channel_gradient_recovers_without_neural_guess(self):
        yy, xx = np.indices((150, 180))
        truth = np.stack((40+xx//2, 80+yy//2, 200-xx//2), axis=2).astype(np.uint8)
        mask = np.zeros(truth.shape[:2], np.float32); mask[15:130, 78:83] = 1
        dirty = truth.copy(); dirty[mask > 0] = [15, 10, 5]
        painter = HairInpainter(Path('unused'))
        with patch.object(painter, '_infer', side_effect=AssertionError('narrow gap needs no neural model')):
            result = painter.repair(dirty, mask, context_mask=mask)
        np.testing.assert_allclose(result[mask > 0], truth[mask > 0], atol=1)
        np.testing.assert_array_equal(result[mask == 0], dirty[mask == 0])

    def test_high_contrast_multicolor_diagonal_keeps_edge(self):
        yy, xx = np.indices((160, 180))
        truth = np.where((xx+yy > 160)[..., None], [220, 28, 55], [18, 210, 240]).astype(np.uint8)
        mask = np.zeros(truth.shape[:2], bool); mask[20:145, 80:85] = True
        dirty = truth.copy(); dirty[mask] = [10, 8, 5]
        colors, confidence = continue_background(dirty, mask, mask)
        self.assertTrue(np.all(confidence == 1))
        self.assertLess(float(np.mean(np.abs(colors-truth[mask]))), 1)

    def test_donors_exclude_subject_and_unselected_strands(self):
        rng = np.random.default_rng(73)
        first = rng.integers(30, 220, (150, 180, 3), np.uint8)
        context = np.zeros((150, 180), np.uint8)
        context[25:125, 60:115] = 1  # body/uncertain foreground
        context[10:145, 122:125] = 1  # another, unselected strand
        selected = np.zeros_like(context, bool); selected[40:105, 113:120] = True
        second = first.copy(); second[context > 0] = [255, 0, 255]
        first[context > 0] = [0, 255, 0]
        colors1, weights1 = continue_background(first, selected, context)
        colors2, weights2 = continue_background(second, selected, context)
        np.testing.assert_array_equal(colors1, colors2)
        np.testing.assert_array_equal(weights1, weights2)
        self.assertTrue(np.all((weights1 >= 0) & (weights1 <= 1)))

    def test_repeating_multicolor_texture_matches_phase_or_defers(self):
        yy,xx=np.indices((130,150))
        truth=np.where((((xx//13)+(yy//13))%2)[...,None], [235,30,50], [20,190,230]).astype(np.uint8)
        selected=np.zeros((130,150),bool);selected[35:100,70:74]=True
        context=selected.astype(np.uint8)
        dirty=truth.copy();dirty[selected]=[0,0,0]
        colors,weights=continue_background(dirty,selected,context)
        # Trusted matches must continue the pattern's phase rather than
        # average red and cyan. Untrusted matches may defer to LaMa.
        self.assertGreater(np.count_nonzero(weights==1),np.count_nonzero(selected)*.8)
        self.assertLess(float(np.mean(np.abs(colors[weights==1]-truth[selected][weights==1]))),1)

    def test_no_background_and_distant_donors_do_not_claim_local_confidence(self):
        rgb = np.full((512, 512, 3), 190, np.uint8)
        mask = np.zeros((512, 512), bool); mask[260, 250] = True
        context = np.ones((512, 512), np.uint8)
        _, confidence = continue_background(rgb, mask, context)
        self.assertEqual(float(confidence[0]), 0)
        context[:2] = 0
        _, confidence = continue_background(rgb, mask, context)
        self.assertEqual(float(confidence[0]), 0)
        painter = HairInpainter(Path('unused'))
        with patch.object(painter, '_smooth_background', return_value=None), \
             patch.object(painter, '_infer', return_value=np.full((512, 512, 3), 80, np.float32)) as model:
            result = painter.repair(rgb, mask.astype(np.float32), context_mask=context)
        self.assertGreater(model.call_count, 0)
        np.testing.assert_array_equal(result[mask], 80)
        np.testing.assert_array_equal(result[~mask], rgb[~mask])


if __name__ == '__main__':
    unittest.main()
