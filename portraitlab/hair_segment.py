"""Local pretrained BiSeNet hair segmentation for the automatic hair tool.

Publisher: https://github.com/yakhyo/face-parsing (MIT repository license).
Published ResNet18 weights were trained on CelebAMask-HQ. The 19-class
parser's hair class is 17. This module follows the publisher's RGB /255,
ImageNet mean/std, NCHW 512 x 512 input contract. We retain the hair softmax
score rather than interpolating class IDs. Scores are not calibrated
confidence and a coarse semantic hair mask is not a stray-hair detector.

Detected faces supply square head crops, which help small portraits and
groups. With no detected faces the entire image is parsed; callers must
apply their own safety rules before automatically modifying pixels.
No photograph is uploaded and no heuristic mask silently replaces the model.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import threading
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np


MODEL_FILENAME = "hair_face_parser.onnx"
MODEL_SHA256 = "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f"
MODEL_URL = "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx"
MODEL_SOURCE = "https://github.com/yakhyo/face-parsing"
MODEL_LICENSE = "MIT (publisher repository); trained on CelebAMask-HQ"
HAIR_CLASS = 17


class HairSegmenter:
    """Cached CPU semantic head-hair scores, float32 H x W within 0..1.

    Face boxes accept ``(x, y, width, height)`` or mappings containing
    ``bbox=(left, top, right, bottom)``. The parser sees one expanded head
    crop per face and scores are combined by maximum. The head crop protects
    the rest of a large frame from classification noise. Fine flyaway strands
    frequently remain below the parser's resolution and need a separate
    high-resolution detector around this main-hair body.
    """

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self.model_path = self.models_dir / MODEL_FILENAME
        self._session: Any = None
        self._input_name: str | None = None
        self._output_name: str | None = None
        self._cache_key: tuple | None = None
        self._cache_mask: np.ndarray | None = None
        self._lock = threading.RLock()

    @property
    def available(self) -> bool:
        return self.model_path.is_file() and importlib.util.find_spec("onnxruntime") is not None

    @property
    def model_info(self) -> dict[str, Any]:
        return {
            "name": "BiSeNet ResNet18 semantic hair parser",
            "available": self.available,
            "model_path": str(self.model_path),
            "source": MODEL_SOURCE,
            "download": MODEL_URL,
            "license": MODEL_LICENSE,
            "execution_provider": "CPUExecutionProvider",
            "input_contract": "RGB /255; ImageNet mean/std; float32 1 x 3 x 512 x 512",
            "output_contract": "19-class logits; class 17 softmax resized to original crop",
            "limitations": "Coarse hair body, not individual flyaway strands; hats and unusual poses may confuse it.",
            "cached": self._cache_mask is not None,
        }

    def clear_cache(self) -> None:
        with self._lock:
            self._cache_key = None
            self._cache_mask = None

    def _load_session(self) -> Any:
        if self._session is not None:
            return self._session
        if not self.model_path.is_file():
            raise RuntimeError(f"Hair segmentation model is missing: {self.model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is required for local hair segmentation.") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        try:
            session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load local hair segmentation: {exc}") from exc
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or not outputs:
            raise RuntimeError("Unexpected hair parser input/output contract.")
        shape = inputs[0].shape
        if len(shape) != 4 or shape[1:] != [3, 512, 512] or inputs[0].type != "tensor(float)":
            raise RuntimeError("Hair parser must accept float32 N x 3 x 512 x 512 RGB tensors.")
        self._session = session
        self._input_name, self._output_name = inputs[0].name, outputs[0].name
        return session

    @staticmethod
    def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
        array = np.asarray(rgb)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3 or not array.size:
            raise ValueError("Hair segmentation expects nonempty RGB uint8 H x W x 3 pixels.")
        return np.ascontiguousarray(array)

    @staticmethod
    def _preprocess(rgb: np.ndarray) -> np.ndarray:
        small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        small -= np.array([.485, .456, .406], np.float32)
        small /= np.array([.229, .224, .225], np.float32)
        return np.ascontiguousarray(small.transpose(2, 0, 1)[None])

    @staticmethod
    def _decode_output(output: np.ndarray) -> np.ndarray:
        logits = np.asarray(output)
        if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 19 or min(logits.shape[2:]) < 1:
            raise RuntimeError(f"Unexpected 19-class hair parser output dimensions: {logits.shape}.")
        if not np.isfinite(logits).all():
            raise RuntimeError("Hair parser returned nonfinite logits.")
        scores = logits[0].astype(np.float32)
        scores -= np.max(scores, axis=0, keepdims=True)
        np.exp(scores, out=scores)
        return (scores[HAIR_CLASS] / np.sum(scores, axis=0)).astype(np.float32)

    @staticmethod
    def _face_boxes(face_boxes: Iterable[Sequence[float] | Mapping[str, Any]]) -> tuple[tuple[float, ...], ...]:
        boxes = []
        for box in face_boxes:
            if isinstance(box, Mapping):
                values = box.get("bbox")
                if values is None or len(values) < 4:
                    raise ValueError("Face dictionaries require bbox=(left,top,right,bottom).")
                x, y, right, bottom = map(float, values[:4])
                width, height = right - x, bottom - y
            else:
                if len(box) < 4:
                    raise ValueError("Face boxes require x,y,width,height.")
                x, y, width, height = map(float, box[:4])
            if not all(math.isfinite(v) for v in (x, y, width, height)):
                raise ValueError("Face coordinates must be finite.")
            if width <= 0 or height <= 0:
                raise ValueError("Face width and height must be positive.")
            boxes.append((x, y, width, height))
        return tuple(boxes)

    @staticmethod
    def _regions(shape: tuple, boxes: tuple[tuple[float, ...], ...]) -> tuple[tuple[int, int, int, int], ...]:
        height, width = shape[:2]
        regions = []
        for x, y, fw, fh in boxes:
            # Include crown, ears, ponytail roots and hair alongside the head.
            # Keep the complete square unless the photograph itself cuts it off.
            side = max(fw * 3.2, fh * 2.8)
            cx, cy = x + fw * .5, y + fh * .25
            left, top = max(0, math.floor(cx - side / 2)), max(0, math.floor(cy - side / 2))
            right, bottom = min(width, math.ceil(cx + side / 2)), min(height, math.ceil(cy + side / 2))
            if right > left and bottom > top:
                regions.append((left, top, right, bottom))
        return tuple(dict.fromkeys(regions)) if boxes else ((0, 0, width, height),)

    def segment(
        self,
        rgb: np.ndarray,
        face_boxes: Iterable[Sequence[float] | Mapping[str, Any]] = (),
        *, portrait: bool = False,
    ) -> np.ndarray:
        original = self._validate_rgb(rgb)
        boxes = self._face_boxes(face_boxes)
        regions = self._regions(original.shape, boxes)
        if portrait and boxes:
            regions = ((0, 0, original.shape[1], original.shape[0]),) + regions
        key = (original.shape, hashlib.blake2b(memoryview(original), digest_size=16).digest(), regions)
        with self._lock:
            if self._cache_key == key and self._cache_mask is not None:
                return self._cache_mask.copy()
            result = np.zeros(original.shape[:2], np.float32)
            if regions:
                session = self._load_session()
                for left, top, right, bottom in regions:
                    pixels = self._preprocess(original[top:bottom, left:right])
                    output = session.run([self._output_name], {self._input_name: pixels})[0]
                    scores = self._decode_output(output)
                    scores = cv2.resize(scores, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
                    np.maximum(result[top:bottom, left:right], scores, out=result[top:bottom, left:right])
            self._cache_key, self._cache_mask = key, np.clip(result, 0, 1)
            return self._cache_mask.copy()
