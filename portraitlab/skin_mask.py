"""Local face/body skin matte from the original ModelScope whitening model.

Published inference contract: resize the whole RGB photo to long side 800;
send HWC float32 pixels in 0..255 without normalization or a batch dimension;
take the output's LAST channel and divide by 255. This is a rendered matte,
not a 19-class face parsing network or a calibrated skin probability.

Sources:
https://github.com/modelscope/modelscope/blob/master/modelscope/pipelines/cv/skin_retouching_pipeline.py
https://github.com/modelscope/modelscope/blob/master/modelscope/models/cv/skin_retouching/utils.py
https://github.com/aoguai/skin-retouching-onnxruntime
https://github.com/aoguai/LiYing/releases/tag/LiYingModel

The upstream model card declares Apache License 2.0. ModelScope describes the
skin stage as face/body skin segmentation for whitening, with lower reliability
for small portraits and unusual images. Eye/mouth guards below are geometric
estimates from detected face rectangles, not semantic landmark segmentation.
No reference photographs are uploaded and no fallback is silently substituted.
"""

from __future__ import annotations

import hashlib
import importlib.util
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np


MODEL_FILENAME = "skin_retouch_mask.onnx"
MODEL_SHA256 = "d5b2a94201849f24ab4c38f2c56d52b1df6a2e6dd178f0f94e25f21997e5a16a"
MODEL_SOURCE = "https://github.com/aoguai/LiYing/releases/tag/LiYingModel"
UPSTREAM_SOURCE = "https://www.modelscope.cn/models/iic/cv_unet_skin_retouching_torch"


class SkinSegmenter:
    """Cached ONNX face/body skin matte with conservative local postprocessing.

    ``segment(rgb, face_boxes=())`` returns float32 H x W, editable skin=1,
    protected=0, matching original dimensions. Boxes are (x,y,width,height),
    or dictionaries {"bbox": (left,top,right,bottom)}. If faces are supplied,
    approximate eye/brow/lip guards are applied to the neural matte. Without
    detected faces, the model can still select exposed body skin, but provides
    no additional geometric protection for facial features.

    No mask is perfect: inspect the app's mask overlay before batch processing.
    Thresholding is local postprocessing and must not be interpreted as a
    calibrated model confidence. Unlike upstream whitening, no large dilation
    or morphological closing expands selection into adjacent clothing.
    """

    def __init__(self, models_dir: str | Path, edge_threshold: float = 0.12):
        if not np.isfinite(edge_threshold) or not 0 <= edge_threshold < 1:
            raise ValueError("edge_threshold must be in [0, 1).")
        self.models_dir = Path(models_dir)
        self.model_path = self.models_dir / MODEL_FILENAME
        self.edge_threshold = float(edge_threshold)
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
            "name": "Alibaba face/body skin matte",
            "available": self.available,
            "model_path": str(self.model_path),
            "source": MODEL_SOURCE,
            "upstream_source": UPSTREAM_SOURCE,
            "license": "Apache-2.0 (upstream model card)",
            "execution_provider": "CPUExecutionProvider",
            "input_contract": "RGB HWC float32 0..255; entire image long side 800",
            "output_contract": "Last output image channel /255; resized to original H x W",
            "feature_protection": "Approximate eye/brow/lip guards only when face boxes are supplied",
            "limitations": "May miss skin or select skin-like objects; not a semantic face-parts parser.",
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
            raise RuntimeError(f"Skin segmentation model is missing: {self.model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is required for local skin segmentation.") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        try:
            session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load local skin segmentation: {exc}") from exc
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or not outputs:
            raise RuntimeError("Unexpected skin matte model input/output contract.")
        if len(inputs[0].shape) != 3:
            raise RuntimeError("Skin matte model must accept unbatched HWC pixels.")
        png_outputs = [node for node in outputs if "output_png" in node.name]
        if len(png_outputs) == 1:
            output = png_outputs[0]
        elif len(outputs) == 1:
            output = outputs[0]
        else:
            raise RuntimeError("Skin matte model has ambiguous outputs; expected output_png.")
        self._session, self._input_name, self._output_name = session, inputs[0].name, output.name
        return session

    @staticmethod
    def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
        array = np.asarray(rgb)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3 or not array.size:
            raise ValueError("Skin segmentation expects nonempty RGB uint8 H x W x 3 pixels.")
        return np.ascontiguousarray(array)

    @staticmethod
    def _preprocess(rgb: np.ndarray) -> np.ndarray:
        height, width = rgb.shape[:2]
        # Match the original ModelScope helper: truncate the shorter dimension.
        scale = 800.0 / max(height, width)
        target_w, target_h = max(1, int(width * scale)), max(1, int(height * scale))
        if height >= width:
            target_h = 800
        else:
            target_w = 800
        small = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(small, dtype=np.float32)

    @staticmethod
    def _decode_output(output: np.ndarray) -> np.ndarray:
        matte = np.asarray(output)
        # The actual published ONNX graph returns an unbatched image. Accepting
        # alternate tensor layouts would risk interpreting image colors as masks.
        if matte.ndim == 3 and matte.shape[2] in (1, 3, 4):
            matte = matte[..., -1]
        elif matte.ndim != 2:
            raise RuntimeError(f"Unexpected skin matte output dimensions: {matte.shape}.")
        if not matte.size or not np.isfinite(matte).all():
            raise RuntimeError("Skin matte model returned empty or nonfinite pixels.")
        if float(matte.min()) < -1e-4 or float(matte.max()) > 255.001:
            raise RuntimeError("Skin matte values do not follow the published 0..255 contract.")
        return np.clip(matte.astype(np.float32) / 255, 0, 1)

    @staticmethod
    def _feature_guard(shape: tuple, face_boxes: Iterable[Sequence[float] | Mapping[str, Any]]) -> np.ndarray:
        height, width = shape[:2]
        guard = np.ones((height, width), np.float32)
        for box in face_boxes:
            if isinstance(box, Mapping):
                values = box.get("bbox")
                if values is None or len(values) < 4:
                    raise ValueError("Face dictionaries require bbox=(left,top,right,bottom).")
                x, y, right, bottom = (float(v) for v in values[:4])
                w, h = right - x, bottom - y
            else:
                if len(box) < 4:
                    raise ValueError("Face boxes require x,y,width,height.")
                x, y, w, h = (float(v) for v in box[:4])
            if not np.isfinite((x, y, w, h)).all():
                raise ValueError("Face box coordinates must be finite.")
            if w <= 0 or h <= 0:
                continue
            # Protect eye centers with a smaller radius than the legacy face
            # ellipse, leaving under-eye skin available for shadow correction.
            for cx in (.31, .69):
                cv2.ellipse(guard, (round(x + w * cx), round(y + h * .40)),
                            (max(1, round(w * .15)), max(1, round(h * .065))),
                            0, 0, 360, 0.0, -1)
                cv2.ellipse(guard, (round(x + w * cx), round(y + h * .285)),
                            (max(1, round(w * .17)), max(1, round(h * .04))),
                            0, 0, 360, 0.0, -1)
            cv2.ellipse(guard, (round(x + w * .50), round(y + h * .76)),
                        (max(1, round(w * .24)), max(1, round(h * .075))),
                        0, 0, 360, 0.0, -1)
        return guard

    def segment(
        self,
        rgb: np.ndarray,
        face_boxes: Iterable[Sequence[float] | Mapping[str, Any]] = (),
    ) -> np.ndarray:
        original = self._validate_rgb(rgb)
        key = (original.shape, hashlib.blake2b(memoryview(original), digest_size=16).digest())
        with self._lock:
            if self._cache_key != key or self._cache_mask is None:
                input_pixels = self._preprocess(original)
                session = self._load_session()
                raw = session.run([self._output_name], {self._input_name: input_pixels})[0]
                small = self._decode_output(raw)
                # Suppress faint matte halos; never dilate or close onto clothing.
                small = np.clip((small - self.edge_threshold) / (1 - self.edge_threshold), 0, 1)
                matte = cv2.resize(small, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)
                self._cache_key, self._cache_mask = key, np.clip(matte, 0, 1).astype(np.float32)
            result = self._cache_mask.copy()
        return result * self._feature_guard(original.shape, face_boxes)

