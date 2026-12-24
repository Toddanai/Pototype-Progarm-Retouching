"""Detailed alpha can recover detached, faint flyaways without erasing the subject."""
import unittest
import cv2,numpy as np
from portraitlab.hair_outer import ProtectedHairDetector

class HairFilamentTests(unittest.TestCase):
    def test_detailed_alpha_recovers_distant_wisp_and_rejects_background_line(self):
        rgb=np.full((600,440,3),230,np.uint8);prob=np.zeros((600,440),np.float32)
        alpha=np.zeros_like(prob)
        cv2.ellipse(alpha,(240,175),(75,120),0,0,360,1,-1)
        cv2.rectangle(alpha,(205,260),(290,550),1,-1)
        prob[alpha>0]=.95;rgb[alpha>0]=[32,28,25]
        cv2.ellipse(alpha,(245,285),(55,85),0,0,360,1,-1)
        rgb[alpha>0]=[32,28,25]
        # The coarse parser has no distant strand. Detailed matting sees it,
        # while a similar painted backdrop line has no neural alpha evidence.
        line=np.array([[153,170],[140,195],[135,220],[138,250]],np.int32)
        cv2.polylines(rgb,[line],False,(175,173,170),1,cv2.LINE_AA)
        cv2.polylines(alpha,[line],False,.16,2)
        cv2.line(rgb,(112,180),(112,250),(175,173,170),1)
        boxes=[(205,165,90,130)]
        old=ProtectedHairDetector().analyze(rgb,prob,boxes,None,alpha)
        new=ProtectedHairDetector().analyze(rgb,prob,boxes,None,alpha,detailed=True)
        extra=(new.removal>0)&(old.removal==0)
        self.assertGreater(np.count_nonzero(extra[180:255,130:148]),8)
        self.assertFalse(np.any(new.removal[:,108:116]))
        self.assertFalse(np.any(new.removal[new.subject]))

if __name__=='__main__':unittest.main()
