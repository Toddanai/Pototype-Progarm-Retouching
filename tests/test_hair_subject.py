"""Safety regressions: neither automatic, painted nor old eraser settings erase a person."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication
from portraitlab.app import MainWindow
from portraitlab.engine import RetouchSettings
from portraitlab.hair_tools import HairSettings
from portraitlab.hair_outer import ProtectedHairDetector,HairAnalysis,select_painted_flyaways
from portraitlab.hair_safety import subject_guard,composite_hair,constrain_hair_mask
from portraitlab.mask_tools import MaskStroke


class HairSubjectTests(unittest.TestCase):
    def portrait(self):
        rgb=np.full((600,420,3),225,np.uint8)
        subject=np.zeros(rgb.shape[:2],np.uint8);hair=np.zeros_like(subject)
        cv2.ellipse(hair,(210,120),(75,64),0,0,360,1,-1)
        cv2.rectangle(hair,(135,120),(170,410),1,-1)
        cv2.rectangle(subject,(155,300),(320,560),1,-1)
        cv2.ellipse(subject,(220,235),(55,100),0,0,360,1,-1)
        cv2.circle(subject,(322,345),25,1,-1)
        subject|=hair;alpha=subject.astype(np.float32)
        rgb[subject>0]=[180,150,130];rgb[hair>0]=[28,24,22]
        skin=np.zeros_like(alpha);skin[180:265,190:245]=1;skin[335:355,310:330]=1
        line=np.array([[140,270],[120,275],[95,300],[81,309]],np.int32)
        cv2.polylines(rgb,[line],False,(28,24,22),2,cv2.LINE_AA)
        cv2.polylines(alpha,[line],False,.28,3)
        return rgb,hair.astype(np.float32)*.95,[(165,165,110,150)],skin,alpha,subject

    def test_both_searches_protect_core_face_clothes_and_hand_and_find_side_strand(self):
        rgb,p,boxes,skin,alpha,subject=self.portrait()
        analysis=ProtectedHairDetector().analyze(rgb,p,boxes,skin,alpha)
        self.assertGreater(np.count_nonzero(analysis.removal[265:320,75:130]),8)
        core=cv2.erode(subject,np.ones((5,5),np.uint8))>0
        self.assertFalse(np.any(analysis.removal[core]))
        self.assertTrue(np.all(analysis.subject[core]))
        paint=np.ones(p.shape,np.float32)
        # Deliberately request the old dangerous combination. The public brush
        # selector must still permit only exterior thin-line pixels.
        manual=select_painted_flyaways(rgb,paint,HairSettings(100,6,'all',False),analysis)
        self.assertFalse(np.any(manual[analysis.subject]))
        self.assertFalse(np.any(manual[core]))
        proposed=np.zeros_like(rgb)
        result=composite_hair(rgb,proposed,np.maximum(manual,analysis.removal),analysis.subject)
        np.testing.assert_array_equal(result[core],rgb[core])

    def test_final_barrier_rejects_backend_changes_to_unselected_and_subject_pixels(self):
        rgb,p,boxes,skin,alpha,_=self.portrait()
        guard=subject_guard(rgb,p,alpha,boxes,skin)
        malicious=np.full_like(rgb,[255,0,255])
        supplied=np.ones(p.shape,np.float32)
        selection=constrain_hair_mask(supplied,guard)
        selection[:40]=0
        result=composite_hair(rgb,malicious,selection,guard)
        np.testing.assert_array_equal(result[guard],rgb[guard])
        np.testing.assert_array_equal(result[:40],rgb[:40])
        np.testing.assert_array_equal(result[(selection>0)&~guard],malicious[(selection>0)&~guard])

    def test_missing_face_fails_closed_for_both_automatic_and_whole_image_paint(self):
        rgb,p,_,skin,alpha,_=self.portrait()
        analysis=ProtectedHairDetector().analyze(rgb,p,(),skin,alpha)
        self.assertTrue(np.all(analysis.subject))
        self.assertFalse(np.any(analysis.removal))
        manual=select_painted_flyaways(rgb,np.ones(p.shape,np.float32),HairSettings(100,16,'all',False),analysis)
        self.assertFalse(np.any(manual))


class HairAppSubjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.qt=QApplication.instance() or QApplication([])
    def setUp(self):
        self.window=MainWindow();self.window.queue_preview=Mock()
        self.window.segmenter=SimpleNamespace(available=True,segment=lambda rgb:np.zeros(rgb.shape[:2],np.float32))
        self.detect=patch('portraitlab.app.detect_skin_mask',side_effect=lambda rgb:(np.zeros(rgb.shape[:2],np.float32),[]));self.detect.start()
    def tearDown(self):
        self.detect.stop();self.window.timer.stop();self.window.close();self.window.deleteLater();self.qt.processEvents()

    def test_auto_and_manual_share_final_barrier_even_if_backend_ignores_mask(self):
        w=self.window;rgb=np.full((160,200,3),210,np.uint8)
        guard=np.zeros((160,200),bool);guard[:,30:140]=True
        removal=np.ones(guard.shape,np.float32) # faulty detector also selects the face
        analysis=HairAnalysis(removal,guard,np.ones_like(removal),guard.astype(np.uint8))
        w.prepare_hair_analysis=Mock(return_value=analysis)
        w.hair_inpainter=SimpleNamespace(available=True,repair=Mock(side_effect=lambda src,*a,**k:np.full_like(src,20)))
        strokes=(MaskStroke(((0.,.5),(1.,.5)),.4),)
        with patch.object(w,'hair_settings',return_value=HairSettings()):
            result,_,_=w.render(rgb,RetouchSettings(exposure=.2),False,hair_settings=HairSettings(100,16,'all',False),hair_strokes=strokes,hair_auto_strength=100)
            base,_,_=w.render(rgb,RetouchSettings(exposure=.2),False)
        np.testing.assert_array_equal(result[guard],base[guard])
        self.assertTrue(np.any(result[~guard]!=base[~guard]))
        w.hair_inpainter.repair.assert_called_once() # no second inpaint can undo the first guard
        supplied=w.hair_inpainter.repair.call_args.args[1]
        self.assertFalse(np.any(supplied[guard]))

    def test_unavailable_subject_model_stops_instead_of_using_unprotected_eraser(self):
        w=self.window;w.hair_matting=SimpleNamespace(available=False)
        rgb=np.full((50,60,3),200,np.uint8)
        with self.assertRaises(RuntimeError):
            w.render(rgb,RetouchSettings(),False,hair_settings=HairSettings(100,16,'all',False),hair_strokes=(MaskStroke(((.1,.1),(.9,.9)),.4),),hair_auto_strength=100)

    def test_legacy_brush_fields_are_inert_after_removal(self):
        w=self.window;w.set_hair_settings(HairSettings(100,16,'all',False))
        self.assertEqual(w.hair_settings(),HairSettings())
        self.assertFalse(hasattr(w,'hair_tabs'))
        self.assertFalse(hasattr(w,'hair_brush'))


if __name__=='__main__':unittest.main()
