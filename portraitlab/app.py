"""Windows desktop UI. Image processing stays on this computer."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QObject, QRunnable, QThreadPool, QTimer, Signal, QSize, QRectF, QPointF
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QFont, QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QPushButton, QSlider, QCheckBox, QFileDialog, QMessageBox, QScrollArea,
    QListWidget, QListWidgetItem, QFrame, QProgressBar, QSizePolicy, QButtonGroup,
)

from .engine import RetouchSettings, detect_skin_mask, load_image, process, save_image, load_reference_profile
from .ai_backend import NeuralRetoucher
from .skin_mask import SkinSegmenter
from .mask_tools import MaskStroke, apply_strokes
from .hair_tools import HairSettings
from .hair_segment import HairSegmenter
from .hair_auto import cleanup_auto_hair
from .hair_neural import HairMatting, HairInpainter
from .hair_detail import DetailedHairMatting, HairEdgeRefiner
from .hair_outer import ProtectedHairDetector
from .hair_safety import constrain_hair_mask, composite_hair

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = {".jpg", ".jpeg", ".png"}
_render_activity = threading.local()


def render_stage(message):
    callback = getattr(_render_activity, "callback", None)
    if callback is not None:
        callback(0, message)


class RenderResult(tuple):
    """Keep the three-value render API while carrying a tagged preview mask."""
    def __new__(cls, result, skin_mask, boxes, hair_auto_mask=None, subject_guard=None, hair_brush_mask=None):
        value = super().__new__(cls, (result, skin_mask, boxes))
        value.hair_auto_mask = hair_auto_mask
        value.subject_guard = subject_guard
        value.hair_brush_mask = hair_brush_mask
        return value


def load_windows_fonts():
    # Explicit registration also supports sandboxed/offscreen Qt, where the
    # system font registry can be unavailable. Fonts remain in Windows itself.
    font_dir = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Fonts"
    for filename in ("LeelawUI.ttf", "LeelaUIb.ttf", "segoeui.ttf", "segoeuib.ttf"):
        path = font_dir / filename
        if path.is_file():
            QFontDatabase.addApplicationFont(str(path))


def pixmap(rgb):
    pixels = np.ascontiguousarray(rgb)
    h, w = pixels.shape[:2]
    return QPixmap.fromImage(QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy())


class JobSignals(QObject):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(int, str)


class Job(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = JobSignals()

    def run(self):
        try:
            self.signals.done.emit(self.fn(self.signals.progress.emit))
        except Exception as exc:
            logging.exception("Background image task failed")
            self.signals.failed.emit(str(exc))


class PhotoCanvas(QWidget):
    """Fit, zoom, pan and compare two pixel-aligned previews."""
    stroke_finished = Signal(object)
    def __init__(self):
        super().__init__()
        load_windows_fonts()
        self.before = self.after = None
        self.mask_preview = None
        self.mask_color = (69, 224, 188)
        self.compare = False
        self.dragging_split = False
        self.original_only = False
        self.show_mask = False
        self.split = .5
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.drag_origin = None
        self.brush_mode = "pan"
        self.brush_radius = .025
        self.live_points = []
        self.pending_strokes = []
        self.pointer_position = None
        self.setMouseTracking(True)
        self.setMinimumSize(280, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_photo(self, before, after=None, mask=None, reset=False):
        self.before = pixmap(before)
        self.after = pixmap(after if after is not None else before)
        self.set_mask(mask)
        self.pending_strokes = []
        if reset:
            self.live_points = []
            self.original_only = False
            self.dragging_split = False
            self.fit()
        self.update()

    def set_mask(self, mask, color=None):
        if color is not None:
            self.mask_color = color
        if mask is not None:
            rgba = np.zeros((*mask.shape, 4), np.uint8)
            rgba[..., :3] = self.mask_color
            rgba[..., 3] = np.clip(mask * 105, 0, 105).astype(np.uint8)
            h, w = mask.shape
            self.mask_preview = QPixmap.fromImage(QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888).copy())
        else:
            self.mask_preview = None
        self.update()

    def fit(self):
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.update()

    def clear(self):
        self.before = self.after = self.mask_preview = None
        self.live_points = []
        self.pending_strokes = []
        self.fit()

    def image_rect(self):
        if self.before is None:
            return QRectF()
        scale = min((self.width() - 40) / self.before.width(), (self.height() - 48) / self.before.height()) * self.zoom
        width, height = self.before.width() * scale, self.before.height() * scale
        return QRectF((self.width() - width) / 2 + self.pan[0], (self.height() - height) / 2 + self.pan[1], width, height)

    def normalized_point(self, position):
        rect = self.image_rect()
        if rect.isEmpty():
            return None
        return (max(0., min(1., (position.x() - rect.left()) / rect.width())),
                max(0., min(1., (position.y() - rect.top()) / rect.height())))

    def set_brush_mode(self, mode):
        self.brush_mode = mode
        self.live_points = []
        self.drag_origin = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if mode == "pan" else Qt.CursorShape.CrossCursor)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#121719"))
        if self.before is None:
            p.setPen(QPen(QColor("#2c4140"), 2))
            cx, cy = self.width() / 2, self.height() / 2 - 40
            p.drawRoundedRect(int(cx - 72), int(cy - 70), 144, 122, 18, 18)
            p.drawEllipse(int(cx - 17), int(cy - 47), 34, 34)
            p.drawArc(int(cx - 46), int(cy - 2), 92, 72, 0, 180 * 16)
            p.setPen(QColor("#e3eeea"))
            p.setFont(QFont("Leelawadee UI", 17))
            p.drawText(0, int(cy + 80), self.width(), 42, Qt.AlignmentFlag.AlignCenter, "เริ่มจากรูปที่คุณอยากแต่ง")
            p.setFont(QFont("Leelawadee UI", 10))
            p.setPen(QColor("#849b95"))
            p.drawText(0, int(cy + 120), self.width(), 36, Qt.AlignmentFlag.AlignCenter, "ลากรูปมาวาง หรือกดเปิดรูป · JPG / PNG")
            return
        target = self.image_rect()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(target, self.before if self.original_only else self.after, self.before.rect())
        if self.compare and not self.original_only:
            boundary = target.left() + target.width() * self.split
            p.save()
            p.setClipRect(QRectF(target.left(), target.top(), target.width() * self.split, target.height()))
            p.drawPixmap(target, self.before, self.before.rect())
            p.restore()
            p.setPen(QPen(QColor("#effff9"), 1))
            p.drawLine(int(boundary), int(target.top()), int(boundary), int(target.bottom()))
            p.setBrush(QColor("#ebfff7"))
            p.drawEllipse(int(boundary - 12), int(self.height() / 2 - 12), 24, 24)
            p.setPen(QColor("#14251e"))
            p.drawText(int(boundary - 12), int(self.height() / 2 - 12), 24, 24, Qt.AlignmentFlag.AlignCenter, "↔")
        if self.show_mask and self.mask_preview is not None and not self.original_only:
            p.save()
            if self.compare:
                p.setClipRect(QRectF(target.left()+target.width()*self.split, target.top(), target.width()*(1-self.split), target.height()))
            p.drawPixmap(target, self.mask_preview, self.mask_preview.rect())
            p.restore()
        p.save()
        p.setClipRect(target)
        if self.compare and not self.original_only:
            p.setClipRect(QRectF(target.left()+target.width()*self.split,target.top(),target.width()*(1-self.split),target.height()),Qt.ClipOperation.IntersectClip)
        gestures = [] if self.original_only else list(self.pending_strokes)
        if self.live_points and not self.original_only:
            gestures.append(MaskStroke(tuple(self.live_points), self.brush_radius, erase=self.brush_mode == "erase"))
        for gesture in gestures:
            color = QColor(243, 121, 113, 105) if gesture.erase else QColor(*self.mask_color, 105)
            pen = QPen(color, 2 * gesture.radius * max(target.width(), target.height()))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            points = [QPointF(target.left() + x * target.width(), target.top() + y * target.height()) for x, y in gesture.points]
            if len(points) == 1:
                p.drawPoint(points[0])
            for a, b in zip(points[:-1], points[1:]):
                p.drawLine(a, b)
        p.restore()
        if self.brush_mode != "pan" and self.pointer_position is not None and target.contains(self.pointer_position):
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#effff6"), 1))
            radius = self.brush_radius * max(target.width(), target.height())
            p.drawEllipse(self.pointer_position, radius, radius)
        p.setFont(QFont("Leelawadee UI", 9))
        for x, label in ((20, "ต้นฉบับ"), (self.width() - 104, "หลังปรับ")) if self.compare and not self.original_only else ((20, "ต้นฉบับ" if self.original_only else "หลังปรับ"),):
            p.fillRect(x, 16, 84, 28, QColor(16, 23, 23, 210))
            p.setPen(QColor("#d9ebe2"))
            p.drawText(x, 16, 84, 28, Qt.AlignmentFlag.AlignCenter, label)

    def wheelEvent(self, event):
        if self.before is not None:
            self.zoom = max(1.0, min(8.0, self.zoom * (1.18 if event.angleDelta().y() > 0 else 1 / 1.18)))
            if self.zoom == 1:
                self.pan = [0.0, 0.0]
            self.update()

    def mousePressEvent(self, event):
        if self.before is None or not self.isEnabled():
            return
        target = self.image_rect()
        boundary = target.left() + target.width()*self.split
        if (event.button() == Qt.MouseButton.LeftButton and self.compare and not self.original_only
                and self.brush_mode == "pan" and target.contains(event.position())
                and abs(event.position().x()-boundary) <= 14):
            self.dragging_split = True
            self.drag_origin = None
            return
        if event.button() == Qt.MouseButton.LeftButton and self.brush_mode != "pan" and not self.original_only:
            if self.image_rect().contains(event.position()):
                self.live_points = [self.normalized_point(event.position())]
                self.pointer_position = event.position()
                self.update()
        elif event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self.drag_origin = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        self.pointer_position = event.position()
        if self.dragging_split:
            target = self.image_rect()
            self.split = max(.02,min(.98,(event.position().x()-target.left())/max(1,target.width())))
            self.update()
            return
        if self.live_points:
            point = self.normalized_point(event.position())
            if point != self.live_points[-1]:
                self.live_points.append(point)
            self.update()
        elif self.drag_origin is not None:
            delta = event.position() - self.drag_origin
            self.pan[0] += delta.x()
            self.pan[1] += delta.y()
            self.drag_origin = event.position()
            self.update()
        elif self.brush_mode != "pan":
            self.update()

    def mouseReleaseEvent(self, event):
        self.dragging_split = False
        if event.button() == Qt.MouseButton.LeftButton and self.live_points:
            stroke = MaskStroke(tuple(self.live_points), self.brush_radius, erase=self.brush_mode == "erase")
            self.live_points = []
            self.pending_strokes.append(stroke)
            self.stroke_finished.emit(stroke)
            self.update()
        self.drag_origin = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.brush_mode == "pan" else Qt.CursorShape.CrossCursor)

    def leaveEvent(self, event):
        self.pointer_position = None
        self.update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PortraitLab 0.8 — แต่งภาพบนเครื่องคุณ")
        self.resize(1440, 900)
        self.setMinimumSize(1040, 680)
        self.setAcceptDrops(True)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.neural = NeuralRetoucher(ROOT / "models")
        self.segmenter = SkinSegmenter(ROOT / "models")
        self.hair_segmenter = HairSegmenter(ROOT / "models")
        self.hair_matting = HairMatting(ROOT / "models")
        self.hair_detail = DetailedHairMatting(ROOT / "models")
        self.hair_edge_refiner = HairEdgeRefiner(ROOT / "models")
        self.hair_inpainter = HairInpainter(ROOT / "models")
        self.matte_hair_detector = ProtectedHairDetector()
        self._hair_analysis = None
        self._auto_cache_key = None
        self._auto_cache_mask = None
        self._auto_cache_context = None
        try:
            self.reference_profile = load_reference_profile()
        except (OSError, ValueError, KeyError):
            self.reference_profile = None
        self.paths = []
        self.source = None
        self.original = self.preview = self.rendered = None
        self.metadata = {}
        self.mask_edits = {}
        self.edit_layer = "skin"
        self.last_skin_mask = None
        self.last_auto_hair_mask = None
        self.last_subject_guard = None
        self.source_stamps = {}
        self.sliders = {}
        self.value_labels = {}
        self.generation = 0
        self.preview_busy = False
        self.pending_preview = False
        self.preview_started = 0.
        self.preview_stage = ""
        self.exporting = False
        self.close_pending = False
        self.cancel_event = threading.Event()
        self.jobs = set()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.start_preview)
        self.preview_activity_timer = QTimer(self)
        self.preview_activity_timer.setInterval(1000)
        self.preview_activity_timer.timeout.connect(self.refresh_preview_activity)
        self.build_ui()
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_dialog)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.export_current)
        QShortcut(QKeySequence("Ctrl+0"), self, activated=self.canvas.fit)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo_active)
        self.compare_shortcut = QShortcut(QKeySequence("L"), self, activated=self.toggle_compare)
        self.original_shortcut = QShortcut(QKeySequence("P"), self, activated=self.toggle_original)
        self.compare_shortcut.setAutoRepeat(False)
        self.original_shortcut.setAutoRepeat(False)
        self.setStyleSheet(STYLE)
        self.update_enabled()

    def button(self, text, action, primary=False):
        b = QPushButton(text)
        b.clicked.connect(action)
        if primary:
            b.setObjectName("primary")
        return b

    def build_ui(self):
        shell = QWidget()
        self.setCentralWidget(shell)
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QWidget()
        header.setObjectName("header")
        top = QHBoxLayout(header)
        top.setContentsMargins(24, 14, 24, 14)
        brand = QLabel("Portrait<span style='color:#73e0ba'>Lab</span>")
        brand.setObjectName("brand")
        top.addWidget(brand)
        tag = QLabel("PERSONAL EDITION  /  0.8")
        tag.setObjectName("muted")
        top.addWidget(tag)
        top.addStretch()
        top.addWidget(QLabel("●  ประมวลผลบนเครื่องคุณ"))
        self.open_btn = self.button("เปิดรูป", self.open_dialog)
        self.export_btn = self.button("บันทึกภาพ", self.export_current, True)
        top.addWidget(self.open_btn)
        top.addWidget(self.export_btn)
        layout.addWidget(header)
        body = QHBoxLayout()
        body.setSpacing(0)
        body.setContentsMargins(0, 0, 0, 0)
        library = QWidget()
        library.setObjectName("library")
        library.setFixedWidth(180)
        lib = QVBoxLayout(library)
        lib.setContentsMargins(14, 22, 14, 14)
        self.library_label = QLabel("รูปภาพ  /  0")
        self.library_label.setObjectName("section")
        lib.addWidget(self.library_label)
        self.file_list = QListWidget()
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.file_list.setSpacing(6)
        self.file_list.currentRowChanged.connect(self.select_photo)
        lib.addWidget(self.file_list)
        self.batch_btn = self.button("บันทึกทั้งชุด", self.export_batch)
        lib.addWidget(self.batch_btn)
        lib.addWidget(QLabel("เลือกได้หลายรูปพร้อมกัน\nปรับค่ารูปปัจจุบัน แล้วบันทึกทั้งชุด"))
        body.addWidget(library)
        center = QWidget()
        mid = QVBoxLayout(center)
        mid.setContentsMargins(18, 16, 18, 14)
        self.image_info = QLabel("พื้นที่แต่งภาพ")
        self.image_info.setObjectName("muted")
        mid.addWidget(self.image_info)
        self.canvas = PhotoCanvas()
        self.canvas.stroke_finished.connect(self.commit_mask_stroke)
        mid.addWidget(self.canvas, 1)
        view_help = QHBoxLayout()
        self.view_hint = QLabel("L เทียบซ้าย–ขวา · P ดูก่อนแต่ง · เลื่อนเมาส์ซูม")
        self.view_hint.setObjectName("muted")
        self.view_hint.setWordWrap(True)
        view_help.addWidget(self.view_hint, 1)
        view_help.addWidget(self.button("พอดีจอ", self.canvas.fit))
        mid.addLayout(view_help)
        body.addWidget(center, 1)
        self.adjust_scroll = QScrollArea()
        self.adjust_scroll.setWidgetResizable(True)
        self.adjust_scroll.setFixedWidth(300)
        panel = QWidget()
        panel.setObjectName("panel")
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(10, 20, 10, 20)
        controls.setSpacing(12)
        controls.addWidget(self.section("เริ่มจากสไตล์ที่ชอบ"))
        presets = QHBoxLayout()
        presets.addWidget(self.button("ธรรมชาติ", lambda: self.apply_style("natural")))
        presets.addWidget(self.button("สว่างนุ่ม", lambda: self.apply_style("soft")))
        controls.addLayout(presets)
        self.reference_button = self.button("สตูดิโอตามตัวอย่าง", lambda: self.apply_style("reference"))
        self.reference_button.setEnabled(self.reference_profile is not None)
        controls.addWidget(self.reference_button)
        controls.addWidget(self.section("รีทัชผิว"))
        self.ai_box = QCheckBox("ใช้ AI ปรับผิว")
        self.ai_box.setChecked(self.neural.available)
        self.ai_box.setEnabled(self.neural.available)
        self.ai_box.setToolTip("โมเดลปรับแสงบนผิว โดยผสมรายละเอียดจากภาพต้นฉบับ")
        self.ai_box.toggled.connect(self.queue_preview)
        controls.addWidget(self.ai_box)
        model_label = QLabel("พร้อมใช้ AI · ภาพอยู่ในเครื่อง" if self.neural.available else "ยังไม่มีโมเดล AI · ใช้การปรับผิวทั่วไปได้")
        model_label.setWordWrap(True)
        model_label.setObjectName("muted")
        controls.addWidget(model_label)
        self.add_slider(controls, "skin_smooth", "ผิวเนียน", 0, 100)
        self.add_slider(controls, "reference_style", "โทนผิวตามตัวอย่าง", 0, 100, "ปรับแสงและสีเฉพาะผิว จากชุดภาพ Before/After ที่คุณให้")
        self.sliders["reference_style"].setEnabled(self.reference_profile is not None)
        self.add_slider(controls, "blemish", "ลดจุดเล็ก", 0, 100, "ลดจุดเข้มหรือแดงขนาดเล็กด้วยการประมวลผลภาพ อาจกระทบไฝและกระ")
        self.add_slider(controls, "skin_tone", "สีผิวสม่ำเสมอ", 0, 100)
        self.add_slider(controls, "skin_light", "เพิ่มแสงเฉพาะผิว", 0, 100)
        self.add_slider(controls, "skin_shadows", "ลดเงาบนผิว", 0, 100, "ช่วยยกบริเวณผิวที่มืดกว่าผิวข้างเคียง โดยคงตาและปากตามพื้นที่ที่เลือก")
        self.mask_box = QCheckBox("ดูบริเวณที่ปรับผิว")
        self.mask_box.setToolTip("แสดงพื้นที่โดยประมาณที่เลือกจากใบหน้าด้านหน้า")
        self.mask_box.toggled.connect(self.toggle_mask)
        controls.addWidget(self.mask_box)
        self.face_label = QLabel("เปิดรูปเพื่อตรวจหาใบหน้า")
        self.face_label.setWordWrap(True)
        self.face_label.setObjectName("muted")
        controls.addWidget(self.face_label)
        controls.addWidget(self.section("แก้บริเวณผิว"))
        modes = QHBoxLayout()
        self.mask_modes = QButtonGroup(self)
        for index, text in enumerate(("เลื่อน", "เพิ่มผิว", "ลบพื้นที่")):
            button = QPushButton(text)
            button.setCheckable(True)
            self.mask_modes.addButton(button, index)
            modes.addWidget(button)
        self.mask_modes.button(0).setChecked(True)
        self.mask_modes.idClicked.connect(self.set_mask_mode)
        controls.addLayout(modes)
        brush_row = QHBoxLayout()
        brush_row.addWidget(QLabel("ขนาดแปรง"))
        self.brush_size_label = QLabel("25")
        brush_row.addStretch()
        brush_row.addWidget(self.brush_size_label)
        controls.addLayout(brush_row)
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(5, 100)
        self.brush_slider.setValue(25)
        self.brush_slider.valueChanged.connect(self.set_brush_size)
        controls.addWidget(self.brush_slider)
        correction = QHBoxLayout()
        self.undo_mask_button = self.button("ย้อนแปรง", self.undo_mask)
        self.clear_mask_button = self.button("คืนพื้นที่ AI", self.clear_mask)
        correction.addWidget(self.undo_mask_button)
        correction.addWidget(self.clear_mask_button)
        controls.addLayout(correction)
        self.mask_edit_label = QLabel("แก้เฉพาะรูปนี้ · 0 ครั้ง")
        self.mask_edit_label.setObjectName("muted")
        controls.addWidget(self.mask_edit_label)
        controls.addWidget(self.section("เส้นผม"))
        locked = QLabel("เก็บเฉพาะผมชี้ฟูนอกทรง · ป้องกันตัวแบบเสมอ")
        locked.setWordWrap(True)
        locked.setObjectName("muted")
        controls.addWidget(locked)
        self.auto_hair_button = self.button("เก็บผมชี้ฟูอัตโนมัติ", self.start_auto_hair, True)
        self.auto_hair_button.setEnabled(self.hair_refinement_available())
        controls.addWidget(self.auto_hair_button)
        auto_row = QHBoxLayout()
        auto_row.addWidget(QLabel("ความแรง"))
        auto_row.addStretch()
        self.hair_auto_label = QLabel("0")
        self.hair_auto_label.setObjectName("value")
        auto_row.addWidget(self.hair_auto_label)
        controls.addLayout(auto_row)
        self.hair_auto_strength = QSlider(Qt.Orientation.Horizontal)
        self.hair_auto_strength.setRange(0, 100)
        self.hair_auto_strength.setEnabled(self.hair_refinement_available())
        self.hair_auto_strength.valueChanged.connect(self.hair_auto_changed)
        controls.addWidget(self.hair_auto_strength)
        self.hair_auto_status = QLabel(self.hair_ready_text())
        self.hair_auto_status.setWordWrap(True)
        self.hair_auto_status.setObjectName("muted")
        controls.addWidget(self.hair_auto_status)
        self.hair_box = QCheckBox("ดูเส้นที่ AI เลือก (สีฟ้า)")
        self.hair_box.setToolTip("แสดงเฉพาะเส้นผมชี้ฟูที่ระบบเลือกเก็บ โดยกันตัวแบบไว้")
        self.hair_box.toggled.connect(self.toggle_hair_mask)
        controls.addWidget(self.hair_box)
        self.clear_hair_button = self.button("คืนผมเดิม", self.clear_hair)
        controls.addWidget(self.clear_hair_button)
        controls.addWidget(self.section("แสงและสี"))
        self.add_slider(controls, "exposure", "ความสว่าง", -200, 200)
        self.add_slider(controls, "contrast", "คอนทราสต์", -100, 100)
        self.add_slider(controls, "warmth", "อุณหภูมิสี", -100, 100)
        self.add_slider(controls, "saturation", "ความสดของสี", -100, 100)
        controls.addSpacing(8)
        saved = QHBoxLayout()
        saved.addWidget(self.button("เก็บพรีเซ็ต", self.save_preset))
        saved.addWidget(self.button("เปิดพรีเซ็ต", self.load_preset))
        controls.addLayout(saved)
        controls.addWidget(self.button("คืนค่าทั้งหมด", self.reset_settings))
        controls.addWidget(QLabel("เริ่มปรับเบา ๆ แล้วซูมดูผิว\nก่อนบันทึกภาพเต็มขนาด"))
        controls.addStretch()
        self.adjust_scroll.setWidget(panel)
        body.addWidget(self.adjust_scroll)
        layout.addLayout(body, 1)
        footer = QWidget()
        footer.setObjectName("footer")
        foot = QHBoxLayout(footer)
        foot.setContentsMargins(20, 7, 20, 7)
        self.status = QLabel("พร้อมเริ่มงาน · เปิดรูปหรือวางไฟล์ลงในหน้าต่าง")
        foot.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(160)
        self.progress.setVisible(False)
        foot.addWidget(self.progress)
        self.cancel_button = self.button("ยกเลิกหลังรูปนี้", lambda: self.cancel_event.set())
        self.cancel_button.setVisible(False)
        foot.addWidget(self.cancel_button)
        layout.addWidget(footer)

    def section(self, text):
        label = QLabel(text)
        label.setObjectName("section")
        return label

    def add_slider(self, layout, name, text, low, high, tip=None):
        row = QHBoxLayout()
        label = QLabel(text)
        if tip:
            label.setToolTip(tip)
        row.addWidget(label)
        row.addStretch()
        value = QLabel("0.00 EV" if name == "exposure" else "0")
        value.setObjectName("value")
        row.addWidget(value)
        layout.addLayout(row)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(0)
        slider.valueChanged.connect(lambda v, key=name: self.slider_changed(key, v))
        self.sliders[name] = slider
        self.value_labels[name] = value
        layout.addWidget(slider)

    def slider_changed(self, name, value):
        self.value_labels[name].setText(f"{value / 100:+.2f} EV" if name == "exposure" else str(value))
        self.queue_preview()

    def settings(self):
        values = {name: slider.value() for name, slider in self.sliders.items()}
        values["exposure"] /= 100
        return RetouchSettings(**values)

    def set_settings(self, values):
        for name, slider in self.sliders.items():
            v = float(values.get(name, 0))
            slider.blockSignals(True)
            slider.setValue(round(v * 100) if name == "exposure" else round(v))
            slider.blockSignals(False)
            self.value_labels[name].setText(f"{slider.value() / 100:+.2f} EV" if name == "exposure" else str(slider.value()))
        self.queue_preview()

    def hair_settings(self):
        # Kept only for callers loading old presets; brush settings do nothing.
        return HairSettings()

    def set_hair_settings(self, values):
        pass

    def hair_auto_changed(self, value):
        self.hair_auto_label.setText(str(value))
        self.update_mask_buttons()
        self.queue_preview()

    def set_hair_auto_strength(self, value):
        value = float(value)
        if not np.isfinite(value) or not 0 <= value <= 100:
            raise ValueError("ความแรงเก็บผมอัตโนมัติต้องอยู่ระหว่าง 0 ถึง 100")
        self.hair_auto_strength.setValue(round(value) if self.hair_refinement_available() else 0)

    def start_auto_hair(self):
        if self.original is None or self.exporting or not self.hair_refinement_available():
            return
        self.activate_layer("hair")
        self.hair_box.setChecked(False)
        self.hair_auto_strength.setValue(100)
        self.queue_preview()

    def apply_style(self, style):
        values = dict(skin_smooth=28, blemish=8, skin_tone=12, exposure=.08, contrast=0, warmth=0, saturation=0)
        if style == "soft":
            values.update(skin_smooth=38, skin_tone=18, exposure=.22, contrast=-8, warmth=4, saturation=-4)
        if style == "reference" and self.reference_profile is not None:
            values = self.reference_profile["recommended_settings"]
            if self.neural.available:
                self.ai_box.setChecked(True)
        self.set_settings(values)

    def reset_settings(self):
        if self.source is not None:
            self.mask_edits[str(self.source)] = []
        self.canvas.pending_strokes = []
        self.mask_modes.button(0).setChecked(True)
        self.canvas.set_brush_mode("pan")
        self.update_mask_buttons()
        self.set_hair_settings(HairSettings())
        self.set_hair_auto_strength(0)
        self.set_settings({})

    def toggle_compare(self):
        if self.canvas.before is None:
            return
        if self.canvas.original_only:
            self.canvas.original_only = False
            self.canvas.compare = True
        else:
            self.canvas.compare = not self.canvas.compare
        self.canvas.dragging_split = False
        self.refresh_view_hint()
        self.canvas.update()

    def toggle_original(self):
        if self.canvas.before is None:
            return
        self.canvas.original_only = not self.canvas.original_only
        self.canvas.dragging_split = False
        self.refresh_view_hint()
        self.canvas.update()

    def show_original(self, show):
        self.canvas.original_only = bool(show)
        self.refresh_view_hint()
        self.canvas.update()

    def refresh_view_hint(self):
        if self.canvas.original_only:
            self.view_hint.setText("กำลังดูภาพก่อนแต่ง · กด P กลับภาพแต่ง")
            self.view_hint.setStyleSheet("color:#ffd185;font-weight:600;")
        elif self.canvas.compare:
            self.view_hint.setText("ซ้าย: ก่อนแต่ง · ขวา: หลังแต่ง · L ปิดภาพเทียบ · P ดูก่อนแต่ง")
            self.view_hint.setStyleSheet("")
        else:
            self.view_hint.setText("L เทียบซ้าย–ขวา · P ดูก่อนแต่ง · เลื่อนเมาส์ซูม")
            self.view_hint.setStyleSheet("")

    def toggle_mask(self, show):
        if show:
            self.activate_layer("skin")
        elif self.edit_layer == "skin" and self.canvas.brush_mode != "pan":
            self.mask_modes.button(0).setChecked(True)
            self.canvas.set_brush_mode("pan")
        self.refresh_overlay()

    def toggle_hair_mask(self, show):
        if show:
            self.activate_layer("hair")
        self.refresh_overlay()

    def activate_layer(self, layer):
        if self.edit_layer != layer:
            self.canvas.live_points = []
            self.canvas.pending_strokes = []
            self.canvas.set_brush_mode("pan")
        self.edit_layer = layer
        other_box = self.hair_box if layer == "skin" else self.mask_box
        if layer == "hair":
            self.mask_modes.button(0).setChecked(True)
            self.canvas.set_brush_mode("pan")
        other_box.blockSignals(True)
        other_box.setChecked(False)
        other_box.blockSignals(False)
        self.canvas.brush_radius = self.brush_slider.value() / 1000
        self.refresh_overlay()

    def refresh_overlay(self):
        if self.preview is None:
            return
        if self.edit_layer == "hair":
            base = self.last_auto_hair_mask if self.last_auto_hair_mask is not None else np.zeros(self.preview.shape[:2], np.float32)
            selection = base.copy()
            if self.last_subject_guard is not None:
                selection = constrain_hair_mask(selection, self.last_subject_guard)
            else:
                selection[:] = 0
            self.canvas.set_mask(selection, (105, 175, 255))
            self.canvas.show_mask = self.hair_box.isChecked()
        else:
            self.canvas.set_mask(self.last_skin_mask, (69, 224, 188))
            self.canvas.show_mask = self.mask_box.isChecked()
        self.canvas.update()

    def current_strokes(self):
        return tuple(self.mask_edits.get(str(self.source), ())) if self.source else ()

    def current_hair_strokes(self):
        return ()

    def set_mask_mode(self, index):
        self.activate_layer("skin")
        mode = ("pan", "add", "erase")[index]
        if mode != "pan":
            self.mask_box.setChecked(True)
        self.canvas.set_brush_mode(mode)

    def set_brush_size(self, value):
        if self.edit_layer == "skin":
            self.canvas.brush_radius = value / 1000
        self.brush_size_label.setText(str(value))
        self.canvas.update()

    def update_mask_buttons(self):
        count = len(self.current_strokes())
        self.undo_mask_button.setEnabled(count > 0 and not self.exporting)
        self.clear_mask_button.setEnabled(count > 0 and not self.exporting)
        self.mask_edit_label.setText(f"แก้เฉพาะรูปนี้ · {count} ครั้ง")
        self.clear_hair_button.setEnabled(self.hair_auto_strength.value() > 0 and not self.exporting)

    def commit_mask_stroke(self, stroke):
        if self.source is None or self.exporting or self.edit_layer != "skin":
            return
        self.mask_edits.setdefault(str(self.source), []).append(stroke)
        self.update_mask_buttons()
        self.queue_preview()

    def undo_active(self):
        if self.edit_layer == "skin":
            self.undo_mask()

    def clear_hair(self):
        if self.source is None or self.exporting:
            return
        self.set_hair_auto_strength(0)
        self.update_mask_buttons()
        self.refresh_overlay()
        self.queue_preview()

    def undo_mask(self):
        if not self.current_strokes() or self.exporting:
            return
        self.mask_edits[str(self.source)].pop()
        self.canvas.pending_strokes = []
        self.canvas.live_points = []
        self.update_mask_buttons()
        self.queue_preview()

    def clear_mask(self):
        if self.source is None or self.exporting:
            return
        self.mask_edits[str(self.source)] = []
        self.canvas.pending_strokes = []
        self.canvas.live_points = []
        self.update_mask_buttons()
        self.queue_preview()

    def open_dialog(self):
        folder = ""
        if self.source is not None and self.source.parent.is_dir():
            folder = str(self.source.parent)
        else:
            try:
                references = json.loads((ROOT / "reference_sources.json").read_text(encoding="utf-8-sig"))
                reference_root = Path(references["base_path"])
                if reference_root.is_dir():
                    folder = str(reference_root)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        paths, _ = QFileDialog.getOpenFileNames(self, "เลือกรูปภาพ", folder, "รูปภาพ (*.jpg *.jpeg *.png)")
        if paths:
            self.open_paths(paths)

    def open_paths(self, paths):
        if self.exporting:
            return
        accepted = [Path(p).resolve() for p in paths if Path(p).suffix.lower() in SUPPORTED]
        if not accepted:
            return
        self.paths = list(dict.fromkeys(accepted))
        self.mask_edits = {str(path): self.mask_edits.get(str(path), []) for path in self.paths}
        self.source_stamps = {str(path): self.source_stamps.get(str(path)) for path in self.paths}
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for path in self.paths:
            item = QListWidgetItem(path.name)
            item.setToolTip(str(path))
            self.file_list.addItem(item)
        self.file_list.blockSignals(False)
        self.library_label.setText(f"รูปภาพ  /  {len(self.paths)}")
        self.file_list.setCurrentRow(0)

    def select_photo(self, row):
        if row < 0 or row >= len(self.paths) or self.exporting:
            return
        try:
            rgb, metadata = load_image(self.paths[row])
            self.original, self.metadata, self.source = rgb, metadata, self.paths[row]
            key = str(self.source)
            stat = self.source.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            if self.source_stamps.get(key) != stamp:
                self.mask_edits[key] = []
            self.source_stamps[key] = stamp
            self.mask_modes.button(0).setChecked(True)
            self.canvas.set_brush_mode("pan")
            self.last_skin_mask = None
            self.last_auto_hair_mask = None
            self.last_subject_guard = None
            h, w = rgb.shape[:2]
            scale = min(1.0, 1400 / max(w, h))
            self.preview = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb.copy()
            self.canvas.set_photo(self.preview, reset=True)
            current_item = self.file_list.item(row)
            if current_item is not None:
                from PySide6.QtGui import QIcon
                current_item.setIcon(QIcon(pixmap(self.preview).scaled(48, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)))
                self.file_list.setIconSize(QSize(48, 64))
            self.image_info.setText(f"{self.source.name}   ·   {w:,} × {h:,} px")
            self.face_label.setText("กำลังตรวจหาใบหน้า…")
            self.update_enabled()
            self.queue_preview()
        except Exception as exc:
            self.generation += 1
            self.pending_preview = False
            self.timer.stop()
            self.original = self.preview = self.rendered = None
            self.source = None
            self.metadata = {}
            self.last_skin_mask = None
            self.last_auto_hair_mask = None
            self.last_subject_guard = None
            self.canvas.clear()
            self.image_info.setText("เปิดรูปไม่สำเร็จ")
            self.face_label.setText("เลือกรูปอื่นเพื่อเริ่มแต่งภาพ")
            self.update_enabled()
            self.error("เปิดรูปไม่สำเร็จ", str(exc))

    def queue_preview(self, *args):
        # Editing means evaluating the edited result. A latched P view must
        # not keep hiding every new preview, including on the next photo.
        if self.canvas.original_only:
            self.canvas.original_only = False
            self.canvas.update()
        self.refresh_view_hint()
        self.generation += 1
        self.pending_preview = True
        if self.preview is not None:
            if not self.preview_busy and not self.exporting:
                self.status.setText("เตรียมแสดงภาพที่ปรับ…")
            self.timer.start(180)
        self.refresh_preview_activity()

    def refresh_preview_activity(self):
        if not self.preview_busy or self.exporting:
            return
        elapsed = max(0., time.perf_counter()-self.preview_started)
        waiting = " · รอแสดงค่าล่าสุด" if self.pending_preview else ""
        self.status.setText(f"{self.preview_stage} · {elapsed:.0f} วินาที{waiting}")

    def finish_preview_activity(self):
        self.preview_activity_timer.stop()
        if not self.exporting:
            self.progress.setVisible(False)

    def hair_refinement_available(self):
        return self.hair_segmenter.available and self.hair_matting.available

    def hair_ready_text(self):
        if not self.hair_refinement_available():
            return "รอโมเดลล็อกตัวแบบ · เปิด start.bat เพื่อเตรียมโมเดล"
        if self.hair_refinement_available():
            return ("AI ขอบผมละเอียด · ป้องกันตัวแบบเสมอ" if self.hair_detail.available
                    else "AI มาตรฐาน · ยังไม่มีโมเดลขอบผมละเอียด")

    def prepare_hair_analysis(self, rgb, boxes, skin_mask):
        if not self.hair_refinement_available():
            raise RuntimeError("โมเดลป้องกันตัวแบบยังไม่พร้อม จึงยังไม่เก็บผม กรุณาเปิด start.bat เพื่อเตรียมโมเดล")
        key = (rgb.shape, hashlib.blake2b(np.ascontiguousarray(rgb).tobytes(), digest_size=16).digest(),
               tuple(tuple(box) for box in boxes),
               hashlib.blake2b(np.ascontiguousarray(skin_mask).tobytes(), digest_size=16).digest(),
               self.hair_refinement_available(), self.hair_detail.available, self.hair_edge_refiner.available)
        if key != self._auto_cache_key:
            render_stage("กำลังแยกบริเวณเส้นผม…")
            probability = self.hair_segmenter.segment(rgb, boxes, portrait=True)
            render_stage("กำลังสร้างพื้นที่ป้องกันตัวแบบ…")
            alpha = self.hair_matting.segment(rgb, boxes, portrait=True)
            if self.hair_detail.available:
                render_stage("กำลังวิเคราะห์ขอบผมด้วย AI…")
                detailed = self.hair_detail.segment(rgb, boxes)
                if self.hair_edge_refiner.available:
                    render_stage("กำลังตรวจรายละเอียดเส้นผม…")
                    detailed = self.hair_edge_refiner.refine(rgb, detailed, boxes, probability)
                render_stage("กำลังเลือกเส้นผมชี้ฟูนอกตัวแบบ…")
                analysis = self.matte_hair_detector.analyze(rgb, probability, boxes, skin_mask, detailed, protection_alpha=alpha, detailed=True)
            else:
                analysis = self.matte_hair_detector.analyze(rgb, probability, boxes, skin_mask, alpha)
            self._auto_cache_key, self._hair_analysis = key, analysis
            self._auto_cache_mask, self._auto_cache_context = analysis.removal, analysis.context
        return self._hair_analysis

    def automatic_hair_selection(self, rgb, boxes, skin_mask):
        return self.prepare_hair_analysis(rgb, boxes, skin_mask).removal.copy()

    def render(self, rgb, settings, use_ai, strokes=(), hair_settings=None, hair_strokes=(), hair_auto_strength=0):
        render_stage("กำลังตรวจหาใบหน้าและผิว…")
        fallback_mask, boxes = detect_skin_mask(rgb)
        mask = self.segmenter.segment(rgb) if self.segmenter.available else fallback_mask
        protection = mask
        if strokes:
            mask = apply_strokes(mask, strokes)
        if use_ai and settings.skin_smooth and self.neural.available and boxes:
            render_stage("กำลังปรับผิวด้วย AI…")
            base = self.neural.retouch(rgb, boxes, strength=settings.skin_smooth, skin_mask=mask)
            # Neural blend-map correction handles uneven illumination; restrained
            # texture softening supplies the softer surface seen in the references.
            result = process(base, replace(settings, skin_smooth=settings.skin_smooth * .7), mask)
        else:
            render_stage("กำลังปรับผิวและแสงสี…")
            result = process(rgb, settings, mask)
        auto_mask = guard = None
        # Legacy painted selections/settings are deliberately ignored. Only the
        # automatic selector is allowed to authorize a hair correction.
        if hair_auto_strength:
            analysis = self.prepare_hair_analysis(rgb, boxes, protection)
            guard = analysis.subject
            auto_mask = constrain_hair_mask(analysis.removal, guard, analysis.search)
            combined = auto_mask * (hair_auto_strength/100)
            if np.any(combined > .001):
                render_stage("กำลังซ่อมฉากหลังบริเวณเส้นผม…")
                if self.hair_inpainter.available:
                    proposal = self.hair_inpainter.repair(result, combined, 100, context_mask=analysis.context)
                else:
                    proposal = cleanup_auto_hair(result, combined, 100)
                result = composite_hair(result, proposal, combined, guard)
        return RenderResult(result, mask, boxes, auto_mask, guard)

    def render_selected(self, rgb, settings, use_ai, strokes, hair_settings=None, hair_strokes=(), hair_auto_strength=0):
        if hair_auto_strength:
            return self.render(rgb, settings, use_ai, strokes, hair_auto_strength=hair_auto_strength)
        return self.render(rgb, settings, use_ai, strokes)

    def submit(self, fn, success, failure):
        job = Job(fn)
        self.jobs.add(job)
        def done(value):
            self.jobs.discard(job)
            try:
                success(value)
            except Exception as exc:
                logging.exception("Task result could not be displayed")
                failure(str(exc))
        def failed(message):
            self.jobs.discard(job)
            failure(message)
        job.signals.done.connect(done)
        job.signals.failed.connect(failed)
        job.signals.progress.connect(self.show_progress)
        self.pool.start(job)

    def start_preview(self):
        if self.preview is None or self.preview_busy or self.exporting:
            return
        token, rgb, settings, use_ai = self.generation, self.preview, self.settings(), self.ai_box.isChecked()
        strokes = self.current_strokes()
        hair_settings, hair_strokes = self.hair_settings(), self.current_hair_strokes()
        auto_strength = self.hair_auto_strength.value()
        self.preview_busy = True
        self.pending_preview = False
        start = time.perf_counter()
        self.preview_started = start
        self.preview_stage = "กำลังล็อกตัวแบบและค้นหาเส้นผม…" if auto_strength and self.last_subject_guard is None else "กำลังปรับภาพ…"
        self.preview_activity_timer.start()
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.refresh_preview_activity()
        logging.info("Preview start generation=%s file=%s auto_hair=%s",token,self.source.name if self.source else "",auto_strength)
        def complete(value):
            self.preview_busy = False
            self.finish_preview_activity()
            result, mask, boxes = value
            logging.info("Preview complete generation=%s current=%s seconds=%.2f",token,self.generation,time.perf_counter()-start)
            if token == self.generation:
                self.rendered = result
                self.last_skin_mask = mask
                self.last_auto_hair_mask = getattr(value, "hair_auto_mask", None)
                self.last_subject_guard = getattr(value, "subject_guard", None)
                self.canvas.set_photo(rgb, result)
                self.refresh_overlay()
                if auto_strength:
                    count = int(np.count_nonzero(self.last_auto_hair_mask)) if self.last_auto_hair_mask is not None else 0
                    self.hair_auto_status.setText("ตรวจและเก็บเส้นผมรอบนอกแล้ว · ซูมดูผลก่อนบันทึก" if count else "ยังไม่พบเส้นผมชี้ฟูที่มั่นใจ · คงตัวแบบไว้")
                elif self.hair_segmenter.available:
                    self.hair_auto_status.setText(self.hair_ready_text())
                if self.segmenter.available:
                    self.face_label.setText(f"พบ {len(boxes)} ใบหน้า · AI แยกบริเวณผิว" if boxes else "AI เลือกบริเวณผิวแล้ว\nไม่พบใบหน้าสำหรับปรับแสงด้วย AI")
                else:
                    self.face_label.setText(f"พบ {len(boxes)} ใบหน้า · พื้นที่ผิวโดยประมาณ" if boxes else "ไม่พบใบหน้าด้านหน้า\nยังปรับแสงและสีได้")
                if not self.exporting:
                    self.status.setText(f"พร้อมบันทึกเต็มขนาด · ภาพตัวอย่าง {time.perf_counter() - start:.1f} วินาที")
            if self.pending_preview:
                self.timer.start(1)
        def failed(message):
            self.preview_busy = False
            self.finish_preview_activity()
            logging.error("Preview failed generation=%s: %s",token,message)
            if token == self.generation:
                self.status.setText("ปรับภาพไม่สำเร็จ · เลื่อนค่าใหม่เพื่อลองอีกครั้ง")
                self.error("ปรับภาพไม่สำเร็จ", message)
            if self.pending_preview:
                self.timer.start(1)
        def preview_task(progress):
            _render_activity.callback = progress
            try:
                return self.render_selected(rgb, settings, use_ai, strokes, hair_settings, hair_strokes, auto_strength)
            finally:
                _render_activity.callback = None
        self.submit(preview_task, complete, failed)

    def update_enabled(self):
        loaded = self.original is not None
        self.export_btn.setEnabled(loaded and not self.exporting)
        self.batch_btn.setEnabled(bool(self.paths) and not self.exporting)
        self.adjust_scroll.setEnabled(loaded and not self.exporting)
        self.file_list.setEnabled(not self.exporting)
        self.open_btn.setEnabled(not self.exporting)
        self.canvas.setEnabled(not self.exporting)
        self.update_mask_buttons()

    def export_current(self):
        if self.original is None or self.exporting:
            return
        initial = self.source.with_name(self.source.stem + "_retouched.jpg")
        filename, selected_filter = QFileDialog.getSaveFileName(self, "บันทึกภาพเต็มขนาด", str(initial), "JPEG (*.jpg);;PNG (*.png)")
        if not filename:
            return
        destination = Path(filename)
        if not destination.suffix:
            destination = destination.with_suffix(".png" if "PNG" in selected_filter else ".jpg")
        originals = set(self.paths)
        if self.source:
            originals.add(self.source.resolve())
        if self.metadata.get("source_path"):
            originals.add(Path(self.metadata["source_path"]).resolve())
        if destination.resolve() in originals:
            self.error("เลือกชื่อไฟล์ใหม่", "บันทึกเป็นอีกไฟล์เพื่อเก็บภาพต้นฉบับไว้")
            return
        rgb, metadata, settings, use_ai = self.original, dict(self.metadata), self.settings(), self.ai_box.isChecked()
        allow_overwrite = destination.exists()
        strokes = self.current_strokes()
        hair_settings, hair_strokes = self.hair_settings(), self.current_hair_strokes()
        auto_strength = self.hair_auto_strength.value()
        self.begin_export()
        def task(progress):
            progress(0, "กำลังรีทัชภาพเต็มขนาด…")
            result, _, _ = self.render_selected(rgb, settings, use_ai, strokes, hair_settings, hair_strokes, auto_strength)
            path = save_image(destination, result, metadata, overwrite=allow_overwrite)
            return {"paths": [str(path)], "errors": []}
        self.submit(task, self.finish_export, self.export_failed)

    def export_batch(self):
        if not self.paths or self.exporting:
            return
        folder = QFileDialog.getExistingDirectory(self, "เลือกโฟลเดอร์สำหรับภาพที่แต่งแล้ว")
        if not folder:
            return
        settings, use_ai, sources, output = self.settings(), self.ai_box.isChecked(), list(self.paths), Path(folder)
        stroke_map = {str(path): tuple(self.mask_edits.get(str(path), ())) for path in sources}
        hair_settings = self.hair_settings()
        auto_strength = self.hair_auto_strength.value()
        stamp_map = {str(path): self.source_stamps.get(str(path)) for path in sources}
        self.begin_export()
        self.progress.setRange(0, len(sources))
        self.cancel_button.setVisible(True)
        def task(progress):
            written, errors = [], []
            for index, source in enumerate(sources):
                if self.cancel_event.is_set():
                    break
                progress(index, f"กำลังบันทึก {index + 1}/{len(sources)} · {source.name}")
                try:
                    if stroke_map[str(source)]:
                        stat = source.stat()
                        if (stat.st_size, stat.st_mtime_ns) != stamp_map[str(source)]:
                            raise RuntimeError("ไฟล์ต้นฉบับเปลี่ยนหลังเปิด กรุณาเปิดรูปใหม่ก่อนใช้แปรงที่ระบายไว้")
                    rgb, metadata = load_image(source)
                    result, _, _ = self.render_selected(rgb, settings, use_ai, stroke_map[str(source)], hair_settings, (), auto_strength)
                    destination = output / (source.stem + "_retouched.jpg")
                    suffix = 2
                    while destination.exists() or destination.resolve() in sources:
                        destination = output / f"{source.stem}_retouched_{suffix}.jpg"
                        suffix += 1
                    save_image(destination, result, metadata)
                    written.append(str(destination))
                except Exception as exc:
                    errors.append(f"{source.name}: {exc}")
                progress(index + 1, f"บันทึกแล้ว {len(written)} ภาพ")
            return {"paths": written, "errors": errors, "cancelled": self.cancel_event.is_set()}
        self.submit(task, self.finish_export, self.export_failed)

    def begin_export(self):
        self.exporting = True
        self.canvas.live_points = []
        self.cancel_event.clear()
        self.update_enabled()
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("กำลังบันทึกภาพเต็มขนาด…")

    def show_progress(self, value, message):
        if self.exporting:
            self.progress.setValue(value)
            self.status.setText(message)
        elif self.preview_busy:
            logging.info("Preview stage: %s", message)
            self.preview_stage = message
            self.refresh_preview_activity()

    def finish_export(self, result):
        self.exporting = False
        self.progress.setVisible(False)
        self.cancel_button.setVisible(False)
        self.update_enabled()
        self.status.setText(f"{'หยุดแล้ว · ' if result.get('cancelled') else ''}บันทึกสำเร็จ {len(result['paths'])} ภาพ")
        if result["errors"]:
            self.error("บางภาพบันทึกไม่สำเร็จ", "\n".join(result["errors"][:8]))
        elif result["paths"] and len(result["paths"]) == 1:
            self.status.setText(f"บันทึกแล้ว · {Path(result['paths'][0]).name}")
        if self.pending_preview:
            self.timer.start(1)

    def export_failed(self, message):
        self.finish_export({"paths": [], "errors": [message]})

    def save_preset(self):
        filename, _ = QFileDialog.getSaveFileName(self, "เก็บพรีเซ็ต", "PortraitLab-preset.json", "พรีเซ็ต (*.json)")
        if filename:
            try:
                destination = Path(filename)
                if destination.suffix.lower() != ".json":
                    raise ValueError("ชื่อไฟล์พรีเซ็ตต้องลงท้ายด้วย .json")
                originals = set(self.paths)
                if self.source:
                    originals.add(self.source.resolve())
                if self.metadata.get("source_path"):
                    originals.add(Path(self.metadata["source_path"]).resolve())
                if destination.resolve() in originals:
                    raise ValueError("เลือกชื่อไฟล์ใหม่เพื่อเก็บภาพต้นฉบับไว้")
                destination.write_text(json.dumps({"version": 5, "settings": asdict(self.settings()), "hair_auto_strength": self.hair_auto_strength.value(), "use_ai": self.ai_box.isChecked()}, ensure_ascii=False, indent=2), encoding="utf-8")
                self.status.setText("เก็บพรีเซ็ตแล้ว")
            except Exception as exc:
                self.error("เก็บพรีเซ็ตไม่สำเร็จ", str(exc))

    def load_preset(self):
        filename, _ = QFileDialog.getOpenFileName(self, "เปิดพรีเซ็ต", "", "พรีเซ็ต (*.json)")
        if filename:
            try:
                data = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
                checked = RetouchSettings(**data["settings"])
                auto_strength = float(data.get("hair_auto_strength", 0))
                if not np.isfinite(auto_strength) or not 0 <= auto_strength <= 100:
                    raise ValueError("ความแรงเก็บผมอัตโนมัติต้องอยู่ระหว่าง 0 ถึง 100")
                self.set_settings(asdict(checked))
                self.set_hair_auto_strength(auto_strength)
                self.ai_box.setChecked(bool(data.get("use_ai", True)) and self.neural.available)
            except Exception as exc:
                self.error("เปิดพรีเซ็ตไม่สำเร็จ", str(exc))

    def error(self, title, message):
        logging.error("%s: %s", title, message)
        if self.close_pending:
            return
        QMessageBox.warning(self, title, message)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.exporting:
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.open_paths([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])

    def closeEvent(self, event):
        self.cancel_event.set()
        self.timer.stop()
        self.preview_activity_timer.stop()
        self.pending_preview = False
        if self.jobs or self.pool.activeThreadCount():
            event.ignore()
            if not self.close_pending:
                self.close_pending = True
                self.setEnabled(False)
                self.status.setText("กำลังจบงานปัจจุบันก่อนปิด…")
                QTimer.singleShot(100, self.finish_close)
            return
        event.accept()

    def finish_close(self):
        if self.jobs or self.pool.activeThreadCount():
            QTimer.singleShot(100, self.finish_close)
        else:
            self.close()


STYLE = """
QWidget { background:#1b2224; color:#dce8e3; font-family:'Leelawadee UI','Segoe UI'; font-size:13px; }
QWidget#header { background:#20292b; border-bottom:1px solid #354043; }
QLabel#brand { font-family:'Segoe UI'; font-size:25px; font-weight:700; }
QLabel#muted { color:#94a7a1; font-size:12px; }
QLabel#section { color:#ecf4ef; font-weight:600; font-size:14px; padding-top:7px; }
QLabel#value { color:#89dcbf; font-family:'Segoe UI'; font-size:11px; }
QWidget#library, QWidget#panel { background:#20282a; }
QWidget#footer { background:#182022; border-top:1px solid #354043; }
QPushButton { background:#2e3b3d; border:1px solid #3b4b4d; border-radius:7px; padding:8px 12px; color:#e4eee8; }
QPushButton:hover { background:#3c5050; border-color:#668d7d; }
QPushButton:pressed { background:#243735; }
QPushButton:checked { background:#406b59; border-color:#85c5a5; }
QPushButton:disabled { color:#73817c; background:#252d2f; border-color:#303a3a; }
QPushButton#primary { background:#84dfba; border:1px solid #84dfba; color:#14281f; font-weight:700; padding:9px 20px; }
QPushButton#primary:hover { background:#a4edce; }
QPushButton#primary:disabled { background:#3b5750; border-color:#3b5750; color:#90a69e; }
QSlider::groove:horizontal { background:#3a4849; height:4px; border-radius:2px; }
QSlider::sub-page:horizontal { background:#69bc9a; border-radius:2px; }
QSlider::handle:horizontal { background:#c1e9d7; width:13px; height:13px; margin:-5px 0; border-radius:7px; }
QCheckBox { spacing:8px; }
QCheckBox::indicator { width:15px; height:15px; border:1px solid #6b857b; border-radius:4px; background:#1a2525; }
QCheckBox::indicator:checked { background:#74cba7; border:3px solid #31584a; }
QListWidget { border:0; background:transparent; outline:0; }
QListWidget::item { background:#293537; border-radius:6px; padding:13px 8px; }
QListWidget::item:selected { background:#334c43; border:1px solid #71b293; }
QScrollArea { border:0; }
QScrollBar:vertical { background:#20282a; width:8px; }
QScrollBar::handle:vertical { background:#4c605a; border-radius:4px; min-height:30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QProgressBar { border:0; background:#34423e; border-radius:4px; text-align:center; }
QProgressBar::chunk { background:#77cca7; border-radius:4px; }
QToolTip { background:#31423c; color:#f3fff8; border:1px solid #6c9381; padding:6px; }
"""


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*")
    args = parser.parse_args(argv)
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(filename=log_dir / "portraitlab.log", level=logging.INFO, encoding="utf-8", format="%(asctime)s %(levelname)s %(message)s")
    logging.info("PortraitLab 0.8 started app=%s python=%s",ROOT,sys.executable)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("PortraitLab")
    app.setFont(QFont("Leelawadee UI", 10))
    window = MainWindow()
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(1440, screen.width() - 50), min(900, screen.height() - 60))
    window.show()
    if args.images:
        QTimer.singleShot(50, lambda: window.open_paths(args.images))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
