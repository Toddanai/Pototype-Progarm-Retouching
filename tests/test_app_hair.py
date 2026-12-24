"""Automatic-only menu, legacy migration, and real L/P keyboard rendering."""
import os,json,tempfile,unittest
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock,patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt,QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QFileDialog,QLabel
from portraitlab.app import MainWindow
from portraitlab.engine import RetouchSettings
from portraitlab.hair_tools import HairSettings
from portraitlab.mask_tools import MaskStroke

class AppHairTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.qt=QApplication.instance() or QApplication([])
 def setUp(self):
  parent=Path(__file__).resolve().parents[3]/'work/hair-ui-tests';parent.mkdir(parents=True,exist_ok=True)
  self.temp=tempfile.TemporaryDirectory(dir=parent);self.folder=Path(self.temp.name)
  self.source=self.folder/'source.png';Image.new('RGB',(240,320),(25,50,90)).save(self.source)
  self.w=MainWindow();self.w.error=Mock();self.w.queue_preview=Mock()
  self.w.show();self.w.open_paths([str(self.source)]);self.w.activateWindow();self.qt.processEvents()
 def tearDown(self):
  self.w.timer.stop();self.w.pending_preview=False;self.w.close();self.w.deleteLater();self.qt.processEvents();self.temp.cleanup()
 def key(self,key):QTest.keyClick(self.w,key);self.qt.processEvents()
 def colors(self):
  canvas=self.w.canvas;im=canvas.grab().toImage();r=canvas.image_rect()
  return [im.pixelColor(round(r.left()+r.width()*x),round(r.center().y())).getRgb()[:3] for x in (.25,.75)]
 def set_distinct_preview(self):
  self.before=np.full((320,240,3),(25,50,90),np.uint8)
  self.after=np.full_like(self.before,(190,160,70))
  self.w.canvas.set_photo(self.before,self.after,reset=True);self.qt.processEvents()
 def test_hair_menu_only_automatic_and_below_skin(self):
  w=self.w
  for name in ('hair_tabs','hair_modes','hair_strength','hair_width','hair_brush','hair_brush_toggle','hair_manual','hair_protect'):
   self.assertFalse(hasattr(w,name),name)
  layout=w.adjust_scroll.widget().layout()
  texts=[layout.itemAt(i).widget().text() for i in range(layout.count()) if isinstance(layout.itemAt(i).widget(),QLabel)]
  self.assertLess(texts.index('รีทัชผิว'),texts.index('เส้นผม'));self.assertLess(texts.index('เส้นผม'),texts.index('แสงและสี'))
  self.assertEqual((w.hair_auto_strength.minimum(),w.hair_auto_strength.maximum(),w.hair_auto_strength.value()),(0,100,0))
 def test_view_toolbar_removed_and_L_toggles_actual_left_right_pixels(self):
  w=self.w;self.set_distinct_preview()
  for name in ('compare_box','split_slider','original_button'):self.assertFalse(hasattr(w,name))
  self.assertFalse(w.canvas.compare);self.assertEqual(self.colors(),[(190,160,70)]*2)
  w.queue_preview.reset_mock();generation=w.generation
  self.key(Qt.Key.Key_L);self.assertTrue(w.canvas.compare);self.assertEqual(self.colors(),[(25,50,90),(190,160,70)])
  self.key(Qt.Key.Key_L);self.assertFalse(w.canvas.compare);self.assertEqual(self.colors(),[(190,160,70)]*2)
  w.queue_preview.assert_not_called();self.assertEqual(w.generation,generation)
  self.assertFalse(w.compare_shortcut.autoRepeat())
 def test_P_is_toggle_and_original_has_no_overlay_and_restores_L_view(self):
  w=self.w;self.set_distinct_preview();self.key(Qt.Key.Key_L)
  w.canvas.set_mask(np.ones((320,240),np.float32));w.canvas.show_mask=True
  self.key(Qt.Key.Key_P);self.assertTrue(w.canvas.original_only)
  self.assertEqual(self.colors(),[(25,50,90)]*2)
  self.key(Qt.Key.Key_P);self.assertFalse(w.canvas.original_only);self.assertTrue(w.canvas.compare)
  self.assertEqual(self.colors()[0],(25,50,90)) # Original half must also have no mask
  self.assertFalse(w.original_shortcut.autoRepeat())
 def test_L_from_original_shows_comparison_and_split_handle_can_be_dragged(self):
  w=self.w;self.set_distinct_preview();self.key(Qt.Key.Key_P);self.key(Qt.Key.Key_L)
  self.assertFalse(w.canvas.original_only);self.assertTrue(w.canvas.compare)
  r=w.canvas.image_rect();start=QPoint(round(r.center().x()),round(r.center().y()));end=QPoint(round(r.left()+r.width()*.7),start.y())
  QTest.mousePress(w.canvas,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,start)
  QTest.mouseMove(w.canvas,end);QTest.mouseRelease(w.canvas,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,end)
  self.assertAlmostEqual(w.canvas.split,.7,delta=.02);self.assertFalse(w.canvas.dragging_split)
  self.assertEqual(w.canvas.pan,[0.,0.])
 def test_auto_stops_skin_brush_but_preserves_skin_strokes(self):
  w=self.w;stroke=MaskStroke(((.2,.2),(.3,.3)),.02)
  w.set_mask_mode(1);w.commit_mask_stroke(stroke);w.auto_hair_button.click()
  self.assertEqual(w.hair_auto_strength.value(),100);self.assertEqual(w.canvas.brush_mode,'pan')
  self.assertEqual(w.current_strokes(),(stroke,));self.assertFalse(w.current_hair_strokes())
  w.commit_mask_stroke(stroke);self.assertEqual(w.current_strokes(),(stroke,))
  w.clear_hair();self.assertEqual(w.hair_auto_strength.value(),0);self.assertEqual(w.current_strokes(),(stroke,))
 def test_legacy_painted_settings_do_not_reenable_removed_workflow(self):
  w=self.w;w.set_hair_settings(HairSettings(100,16,'all',False));self.assertEqual(w.hair_settings(),HairSettings())
  w.segmenter=SimpleNamespace(available=False)
  with patch('portraitlab.app.detect_skin_mask',return_value=(np.zeros((320,240),np.float32),[])),patch.object(w,'prepare_hair_analysis') as analyze:
   result,_,_=w.render(self.w.preview,RetouchSettings(),False,hair_settings=HairSettings(100,16,'all',False),hair_strokes=(MaskStroke(((0.,0.),(1.,1.)),.4),))
  np.testing.assert_array_equal(result,w.preview);analyze.assert_not_called()
 def test_old_preset_keeps_auto_amount_and_new_preset_has_no_brush_fields(self):
  w=self.w;path=self.folder/'preset.json'
  path.write_text(json.dumps({'version':4,'settings':asdict(RetouchSettings(skin_light=30)),'hair_auto_strength':63,'hair':{'strength':100,'mode':'all','protect_skin':False}}))
  with patch.object(QFileDialog,'getOpenFileName',return_value=(str(path),'JSON')):w.load_preset()
  self.assertEqual(w.hair_auto_strength.value(),63);self.assertEqual(w.settings().skin_light,30);self.assertEqual(w.hair_settings(),HairSettings())
  with patch.object(QFileDialog,'getSaveFileName',return_value=(str(path),'JSON')):w.save_preset()
  data=json.loads(path.read_text(encoding='utf-8'));self.assertEqual(data['version'],5)
  self.assertEqual(data['hair_auto_strength'],63);self.assertNotIn('hair',data);self.assertNotIn('strokes',json.dumps(data));w.error.assert_not_called()

if __name__=='__main__':unittest.main()
