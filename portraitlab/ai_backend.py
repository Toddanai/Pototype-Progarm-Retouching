"""Local neural skin smoothing using Alibaba's adaptive blend-map generator.

This is a smoothing/skin-tone model, not the separate local blemish inpainting
model. It predicts a blend layer and applies that layer to the ORIGINAL pixels,
so the output retains the original image dimensions and fine texture.

Upstream model (model card: Apache License 2.0):
https://www.modelscope.cn/models/iic/cv_unet_skin_retouching_torch
ONNX export supplied by the adapter author:
https://github.com/aoguai/LiYing/releases/tag/LiYingModel
Inference contract and blend-layer formula:
https://github.com/aoguai/skin-retouching-onnxruntime

The implementation below is a small independent adapter to that published
inference contract. No photographs or model requests leave this computer.
"""

from __future__ import annotations

import hashlib
import importlib.util
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np


MODEL_FILENAME = "retouch_generator.onnx"
MODEL_SOURCE = "https://github.com/aoguai/LiYing/releases/tag/LiYingModel"
UPSTREAM_SOURCE = "https://www.modelscope.cn/models/iic/cv_unet_skin_retouching_torch"
MODEL_SHA256 = "b09583dc09d9e72d97869ffbe0bdb7d251912271ac4f00e94d2d911410819c1c"


class NeuralRetoucher:
    """Run an ONNX smoothing generator on detected faces with a one-image cache.

    ``face_boxes`` accepts OpenCV-style ``(x, y, width, height)`` sequences.
    For corner coordinates use ``{"bbox": (left, top, right, bottom)}``.
    ``skin_mask`` is optional, H x W (or H x W x 1), with 1/255 meaning editable
    and 0 meaning protected. Supplying a mask with eyes/lips excluded protects
    those pixels exactly. With no mask, the generator controls its full face ROI.

    The full-strength neural result is cached by pixel contents and face boxes.
    Changing strength or the protection mask reuses the same result. Instances
    serialize inference because the desktop preview and batch worker may share
    an instance; the cache is intentionally limited to one original photograph.
    """

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self.model_path = self.models_dir / MODEL_FILENAME
        self._session: Any = None
        self._input_name: str | None = None
        self._output_name: str | None = None
        self._cache_key: tuple | None = None
        self._cache_result: np.ndarray | None = None
        self._lock = threading.RLock()

    @property
    def available(self) -> bool:
        """Whether the model file and ONNX Runtime are installed (no inference)."""
        return self.model_path.is_file() and importlib.util.find_spec("onnxruntime") is not None

    @property
    def model_info(self) -> dict[str, Any]:
        return {
            "name": "Alibaba UNet adaptive blend-map skin smoothing",
            "available": self.available,
            "model_path": str(self.model_path),
            "execution_provider": "CPUExecutionProvider",
            "source": MODEL_SOURCE,
            "upstream_source": UPSTREAM_SOURCE,
            "license": "Apache-2.0 (upstream model card)",
            "capabilities": ["neural skin smoothing", "adaptive blend-map tone correction"],
            "limitations": "Does not run the separate local blemish removal/inpainting networks.",
            "cached": self._cache_result is not None,
        }

    def clear_cache(self) -> None:
        with self._lock:
            self._cache_key = None
            self._cache_result = None

    def _load_session(self) -> Any:
        if self._session is not None:
            return self._session
        if not self.model_path.is_file():
            raise RuntimeError(f"AI smoothing model is missing: {self.model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is required for local AI smoothing.") from exc
        options = ort.SessionOptions()
        # Keep the CPU responsive while the desktop preview computes a face.
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load the local AI smoothing model: {exc}") from exc
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or not outputs:
            raise RuntimeError("Unexpected AI smoothing model input/output contract.")
        self._input_name, self._output_name = inputs[0].name, outputs[0].name
        self._session = session
        return session

    @staticmethod
    def _canonical_boxes(face_boxes: Iterable[Sequence[float] | Mapping[str, Any]]) -> tuple:
        boxes = []
        for box in face_boxes:
            if isinstance(box, Mapping):
                values = box.get("bbox")
                if values is None or len(values) < 4:
                    raise ValueError("A face dictionary requires bbox=(left, top, right, bottom).")
                x, y, right, bottom = (float(v) for v in values[:4])
                width, height = right - x, bottom - y
            else:
                if len(box) < 4:
                    raise ValueError("A face box requires x, y, width and height.")
                x, y, width, height = (float(v) for v in box[:4])
            if not np.isfinite((x, y, width, height)).all():
                raise ValueError("Face coordinates must be finite numbers.")
            if width > 0 and height > 0:
                boxes.append((x, y, width, height))
        return tuple(boxes)

    @staticmethod
    def _expanded_roi(box: tuple, image_shape: tuple) -> tuple[int, int, int, int] | None:
        x, y, width, height = box
        side = max(width, height) * 1.5
        center_x, center_y = x + width / 2, y + height / 2
        image_h, image_w = image_shape[:2]
        left = max(0, min(image_w, round(center_x - side / 2)))
        top = max(0, min(image_h, round(center_y - side / 2)))
        right = max(0, min(image_w, round(center_x + side / 2)))
        bottom = max(0, min(image_h, round(center_y + side / 2)))
        return (left, top, right, bottom) if right > left and bottom > top else None

    @staticmethod
    def _feather(height: int, width: int) -> np.ndarray:
        # The reference contract neutralizes the blend map at crop borders with
        # a 20-pixel ramp in a 500-pixel square, scaled independently per axis.
        ramp_x = max(1.0, width * 20.0 / 500.0)
        ramp_y = max(1.0, height * 20.0 / 500.0)
        x = np.minimum(np.arange(width), np.arange(width)[::-1]) / ramp_x
        y = np.minimum(np.arange(height), np.arange(height)[::-1]) / ramp_y
        return np.clip(np.minimum(y[:, None], x[None, :]), 0, 1).astype(np.float32)[..., None]

    def _infer_full_strength(self, original: np.ndarray, boxes: tuple) -> np.ndarray:
        result = original.copy()
        valid_rois = [self._expanded_roi(box, original.shape) for box in boxes]
        valid_rois = [roi for roi in valid_rois if roi is not None]
        if not valid_rois:
            return result
        session = self._load_session()
        for left, top, right, bottom in valid_rois:
            roi = original[top:bottom, left:right]
            resized = cv2.resize(roi, (512, 512), interpolation=cv2.INTER_LINEAR)
            tensor = np.ascontiguousarray(
                (resized.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
            )
            output = np.asarray(session.run([self._output_name], {self._input_name: tensor})[0])
            if output.shape != (1, 3, 512, 512) or not np.isfinite(output).all():
                raise RuntimeError(f"Unexpected AI blend-map output: {output.shape}.")
            blend_map = np.clip(output[0].transpose(1, 2, 0), 0, 1)
            blend_map = cv2.resize(blend_map, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
            blend_map = (blend_map - 0.5) * self._feather(bottom - top, right - left) + 0.5
            pixels = roi.astype(np.float32) / 255
            corrected = (1 - 2 * blend_map) * pixels * pixels + 2 * blend_map * pixels
            result[top:bottom, left:right] = np.clip(corrected * 255, 0, 255).astype(np.uint8)
            # Exact identity at the border avoids floating point roundoff darkening
            # the source by one level where the neutral map should change nothing.
            result[top, left:right] = original[top, left:right]
            result[bottom - 1, left:right] = original[bottom - 1, left:right]
            result[top:bottom, left] = original[top:bottom, left]
            result[top:bottom, right - 1] = original[top:bottom, right - 1]
        return result

    @staticmethod
    def _prepare_mask(skin_mask: np.ndarray | None, shape: tuple) -> np.ndarray | None:
        if skin_mask is None:
            return None
        mask = np.asarray(skin_mask)
        if mask.shape == (*shape[:2], 1):
            mask = mask[..., 0]
        if mask.shape != shape[:2]:
            raise ValueError("The skin protection mask must match the original image dimensions.")
        mask = mask.astype(np.float32)
        if not np.isfinite(mask).all():
            raise ValueError("The skin protection mask must contain finite numbers.")
        if mask.size and mask.max() > 1:
            mask = mask / 255
        return np.clip(mask, 0, 1)[..., None]

    def retouch(
        self,
        rgb: np.ndarray,
        face_boxes: Iterable[Sequence[float] | Mapping[str, Any]],
        strength: float = 50,
        skin_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return RGB uint8 pixels; strength is 0..100, leaving source untouched."""
        original = np.asarray(rgb)
        if original.ndim != 3 or original.shape[2] != 3 or original.dtype != np.uint8:
            raise ValueError("AI smoothing expects an RGB uint8 array with shape H x W x 3.")
        if not original.size:
            raise ValueError("AI smoothing cannot process an empty image.")
        if not np.isfinite(strength):
            raise ValueError("AI smoothing strength must be a finite number.")
        amount = float(np.clip(strength, 0, 100)) / 100
        boxes = self._canonical_boxes(face_boxes)
        mask = self._prepare_mask(skin_mask, original.shape)
        if amount == 0 or not boxes or (mask is not None and not np.any(mask)):
            return original.copy()
        original = np.ascontiguousarray(original)
        digest = hashlib.blake2b(memoryview(original), digest_size=16).digest()
        key = (original.shape, digest, boxes)
        with self._lock:
            if self._cache_key != key or self._cache_result is None:
                full_result = self._infer_full_strength(original, boxes)
                self._cache_key, self._cache_result = key, full_result
            alpha = amount if mask is None else amount * mask
            pixels = original.astype(np.float32)
            blended = np.rint(pixels + (self._cache_result.astype(np.float32) - pixels) * alpha)
            return np.clip(blended, 0, 255).astype(np.uint8)
