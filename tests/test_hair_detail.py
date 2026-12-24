"""Model contracts, bounded native-resolution refinement, and subject union."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
import unittest
import cv2,numpy as np
from portraitlab.hair_detail import DetailedHairMatting,HairEdgeRefiner
from portraitlab.hair_outer import ProtectedHairDetector
from portraitlab.hair_safety import subject_guard

class HairDetailTests(unittest.TestCase):
    def test_portrait_rgb_normalization_and_vit_trimap_channel_are_distinct(self):
        rgb=np.array([[[255,127,0]]],np.uint8)
        tensor=DetailedHairMatting._preprocess(rgb,(1,1))
        np.testing.assert_allclose(tensor[0,:,0,0],(rgb[0,0]/255-np.array([.485,.456,.406]))/np.array([.229,.224,.225]),atol=1e-6)
        vit=HairEdgeRefiner._preprocess(rgb,np.array([[.5]],np.float32))
        self.assertEqual(vit.shape,(1,4,32,32))
        np.testing.assert_allclose(vit[0,:,0,0],[1,127/127.5-1,-1,.5],atol=1e-6)
        self.assertTrue(vit.flags.c_contiguous)

    def test_portrait_reuses_alpha_and_does_not_expose_cache(self):
        model=DetailedHairMatting(Path('missing'))
        model._size=(1024,1024);model._input='input_image';model._output='output_image'
        rgb=np.full((100,80,3),128,np.uint8)
        session=SimpleNamespace(run=Mock(return_value=[np.full((1,1,1024,1024),np.log(.2/.8),np.float32)]))
        with patch.object(model,'_load_session',return_value=session):
            first=model.segment(rgb,[(10,10,40,50)]);first[:]=1
            second=model.segment(rgb,[(10,10,40,50)])
            np.testing.assert_allclose(second,.2);session.run.assert_called_once()
            changed=rgb.copy();changed[0,0,0]+=1;model.segment(changed,[(10,10,40,50)])
            self.assertEqual(session.run.call_count,2)

    def test_no_face_does_not_run_any_detailed_model(self):
        rgb=np.zeros((80,60,3),np.uint8);alpha=np.ones((80,60),np.float32)
        portrait=DetailedHairMatting(Path('missing'));vit=HairEdgeRefiner(Path('missing'))
        with patch.object(portrait,'_load_session',side_effect=AssertionError()),patch.object(vit,'_infer',side_effect=AssertionError()):
            self.assertFalse(np.any(portrait.segment(rgb,())))
            np.testing.assert_array_equal(vit.refine(rgb,alpha,()),alpha)

    def test_refiner_uses_bounded_tiles_covers_low_edges_and_is_cached(self):
        rgb=np.full((950,730,3),170,np.uint8);coarse=np.zeros((950,730),np.float32)
        coarse[35:940,270:430]=1
        vit=HairEdgeRefiner(Path('missing'));seen=[]
        def infer(tile,trimap):
            self.assertLessEqual(max(tile.shape[:2]),512)
            self.assertTrue(set(np.unique(trimap)).issubset({0,.5,1}))
            seen.append(tile.shape)
            return np.full(trimap.shape,.23,np.float32)
        with patch.object(vit,'_infer',side_effect=infer) as model:
            result=vit.refine(rgb,coarse,[(285,230,150,220)])
            self.assertGreater(len(seen),2)
            self.assertAlmostEqual(float(result[925,260]),.23,places=5)
            self.assertEqual(result[500,350],1)
            np.testing.assert_array_equal(result[0:10,:100],coarse[0:10,:100])
            result[:]=0
            again=vit.refine(rgb,coarse,[(285,230,150,220)])
            self.assertAlmostEqual(float(again[925,260]),.23,places=5)
            self.assertEqual(model.call_count,len(seen))

    def test_malformed_vit_output_is_rejected(self):
        vit=HairEdgeRefiner(Path('missing'));vit._input='pixel_values';vit._output='alphas'
        session=SimpleNamespace(run=lambda *a:[np.full((1,1,64,64),np.nan,np.float32)])
        with patch.object(vit,'_load_session',return_value=session),self.assertRaises(RuntimeError):
            vit._infer(np.zeros((64,64,3),np.uint8),np.zeros((64,64),np.float32))

    def test_detailed_matte_never_withdraws_existing_subject_exclusion(self):
        rgb=np.full((400,280,3),230,np.uint8);prob=np.zeros((400,280),np.float32)
        base=np.zeros_like(prob);base[70:360,70:210]=1
        detail=np.zeros_like(base);detail[90:310,90:190]=1
        boxes=[(95,100,90,130)]
        protected=subject_guard(rgb,prob,base,boxes)
        result=ProtectedHairDetector().analyze(rgb,prob,boxes,None,detail,protection_alpha=base)
        self.assertTrue(np.all(result.subject[protected]));self.assertFalse(np.any(result.removal[protected]))

if __name__=='__main__':unittest.main()
