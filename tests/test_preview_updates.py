"""Real timers and worker delivery: edits must become visible after using P."""
import os,time,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PIL import Image
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication
from portraitlab.app import MainWindow,render_stage

class PreviewUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.qt=QApplication.instance() or QApplication([])
    def setUp(self):
        root=Path(__file__).resolve().parents[3]/'work/preview-debug';root.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=root);self.folder=Path(self.temp.name)
        self.source=self.folder/'source.png';self.second=self.folder/'second.png'
        Image.new('RGB',(160,200),(60,80,100)).save(self.source)
        Image.new('RGB',(160,200),(90,60,70)).save(self.second)
        self.w=MainWindow();self.w.error=Mock();self.w.segmenter=SimpleNamespace(available=False)
        self.detect=patch('portraitlab.app.detect_skin_mask',side_effect=lambda rgb:(np.zeros(rgb.shape[:2],np.float32),[]));self.detect.start()
        self.w.show();self.w.open_paths([str(self.source),str(self.second)]);self.idle()
    def tearDown(self):
        self.w.timer.stop();self.w.pending_preview=False
        self.w.pool.waitForDone(5000);self.qt.processEvents();self.w.close();self.w.deleteLater();self.qt.processEvents()
        self.detect.stop();self.temp.cleanup()
    def idle(self):
        end=time.monotonic()+6
        while time.monotonic()<end:
            self.qt.processEvents()
            if not self.w.preview_busy and not self.w.jobs and not self.w.timer.isActive() and not self.w.pending_preview:return
            time.sleep(.005)
        self.fail('Preview did not return to idle')
    def visible_color(self,x=.75):
        canvas=self.w.canvas;r=canvas.image_rect();image=canvas.grab().toImage()
        return image.pixelColor(round(r.left()+r.width()*x),round(r.center().y())).getRgb()[:3]
    def test_P_then_exposure_really_changes_displayed_pixels_and_keeps_L(self):
        w=self.w;w.toggle_compare();w.toggle_original();self.qt.processEvents()
        before=self.visible_color();self.assertTrue(w.canvas.original_only)
        w.sliders['exposure'].setValue(100);self.idle()
        self.assertFalse(w.canvas.original_only);self.assertTrue(w.canvas.compare)
        self.assertNotEqual(self.visible_color(),before)
        self.assertEqual(self.visible_color(.25),(60,80,100))
        self.assertFalse(w.preview_activity_timer.isActive());self.assertTrue(w.progress.isHidden())
    def test_new_photo_cannot_inherit_latched_original_view(self):
        w=self.w;w.toggle_original();self.assertTrue(w.canvas.original_only)
        w.file_list.setCurrentRow(1);self.idle()
        self.assertFalse(w.canvas.original_only)
        self.assertNotIn('กำลังดูภาพก่อนแต่ง',w.view_hint.text())
        self.assertEqual(w.source,self.second.resolve())
    def test_busy_preview_shows_stage_timer_and_latest_adjustment_is_eventually_applied(self):
        w=self.w;release=threading.Event();started=threading.Event();seen=[]
        def slow(rgb,settings,*args):
            seen.append(settings.exposure)
            if len(seen)==1:
                render_stage('กำลังตรวจรายละเอียดเส้นผม…');started.set();release.wait(4)
            result=np.full_like(rgb,120 if settings.exposure==.2 else 180)
            return result,np.zeros(rgb.shape[:2],np.float32),[]
        w.render_selected=slow
        w.sliders['exposure'].setValue(20)
        end=time.monotonic()+2
        while not started.is_set() and time.monotonic()<end:self.qt.processEvents();time.sleep(.005)
        self.assertTrue(started.is_set());self.qt.processEvents()
        self.assertTrue(w.preview_busy);self.assertTrue(w.progress.isVisible())
        self.assertIn('กำลังตรวจรายละเอียด',w.status.text())
        w.sliders['exposure'].setValue(70)
        self.assertIn('รอแสดงค่าล่าสุด',w.status.text())
        release.set();self.idle()
        self.assertEqual(seen,[.2,.7]);self.assertEqual(self.visible_color(),(180,180,180))
        self.assertFalse(w.preview_busy);self.assertFalse(w.pending_preview)
    def test_malformed_worker_result_reports_error_and_does_not_disable_next_preview(self):
        w=self.w;real=w.render_selected;w.render_selected=lambda *args:None
        w.sliders['exposure'].setValue(30);self.idle()
        w.error.assert_called_once();self.assertFalse(w.preview_busy)
        w.render_selected=real;w.error.reset_mock();w.sliders['exposure'].setValue(90);self.idle()
        w.error.assert_not_called();self.assertNotEqual(self.visible_color(),(60,80,100))
    def test_original_view_is_explicit_and_still_toggles_without_recomputing(self):
        w=self.w;generation=w.generation
        w.toggle_original();self.assertIn('กำลังดูภาพก่อนแต่ง',w.view_hint.text())
        w.toggle_original();self.assertNotIn('กำลังดูภาพก่อนแต่ง',w.view_hint.text())
        self.assertEqual(w.generation,generation)

if __name__=='__main__':unittest.main()
