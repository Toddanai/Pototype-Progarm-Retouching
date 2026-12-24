"""Local portrait matting and LaMa reconstruction for hair cleanup.

MODNet supplies soft foreground evidence, not a flyaway-removal decision.
LaMa only reconstructs an explicitly supplied removal mask. Photographs never
leave this machine. Sources and model hashes are recorded in THIRD_PARTY.md.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import threading

import cv2
import numpy as np

from .hair_auto import _image, _mask
from .hair_segment import HairSegmenter
from .hair_background import continue_background


LAMA_FILENAME = "hair_inpaint_lama.onnx"
LAMA_SHA256 = "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"
MODNET_FILENAME = "hair_matte_modnet.onnx"
MODNET_SHA256 = "5069a5e306b9f5e9f4f2b0360264c9f8ea13b257c7c39943c7cf6a2ec3a102ae"


def _session(path: Path):
    if not path.is_file():
        raise RuntimeError(f"Hair AI model is missing: {path.name}")
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    # Python reads the file so Windows Unicode paths are independent of a
    # backend's filename handling (the same issue affected the face detector).
    return ort.InferenceSession(path.read_bytes(), sess_options=options,
                                providers=["CPUExecutionProvider"])


class HairMatting:
    """MODNet photographic alpha, evaluated on expanded head crops."""

    def __init__(self, models_dir: str | Path):
        self.model_path = Path(models_dir) / MODNET_FILENAME
        self._session = None
        self._input_name = None
        self._output_name = None
        self._cache_key = None
        self._cache_mask = None
        self._lock = threading.RLock()

    @property
    def available(self):
        return self.model_path.is_file() and importlib.util.find_spec("onnxruntime") is not None

    def _load_session(self):
        if self._session is None:
            session = _session(self.model_path)
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if (len(inputs) != 1 or not outputs or len(inputs[0].shape) != 4 or
                    inputs[0].shape[1] != 3 or inputs[0].type != "tensor(float)"):
                raise RuntimeError("Unexpected MODNet RGB input contract.")
            self._input_name, self._output_name = inputs[0].name, outputs[0].name
            self._session = session
        return self._session

    @staticmethod
    def _preprocess(rgb):
        h, w = rgb.shape[:2]
        scale = min(512 / min(h, w), 1024 / max(h, w))
        rh, rw = max(32, int(h * scale) // 32 * 32), max(32, int(w * scale) // 32 * 32)
        pixels = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
        pixels = pixels / 127.5 - 1
        return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])

    def segment(self, rgb, face_boxes=(), *, portrait=False):
        source = _image(rgb)
        boxes = HairSegmenter._face_boxes(face_boxes)
        regions = HairSegmenter._regions(source.shape, boxes)
        key = (source.shape, hashlib.blake2b(memoryview(source), digest_size=16).digest(), regions, portrait)
        with self._lock:
            if key == self._cache_key:
                return self._cache_mask.copy()
            result = np.zeros(source.shape[:2], np.float32)
            session = self._load_session()
            if portrait and boxes:
                tensor = self._preprocess(source)
                full = np.asarray(session.run([self._output_name], {self._input_name: tensor})[0])
                if full.ndim != 4 or full.shape[:2] != (1, 1) or not np.isfinite(full).all():
                    raise RuntimeError("MODNet returned an invalid portrait matte.")
                result = cv2.resize(np.clip(full[0, 0], 0, 1), (source.shape[1], source.shape[0]))
            for x0, y0, x1, y1 in regions:
                tensor = self._preprocess(source[y0:y1, x0:x1])
                raw = np.asarray(session.run([self._output_name], {self._input_name: tensor})[0])
                if (raw.ndim != 4 or raw.shape[:2] != (1, 1) or
                        min(raw.shape[2:]) < 1 or not np.isfinite(raw).all()):
                    raise RuntimeError("MODNet returned an invalid alpha matte.")
                alpha = cv2.resize(raw[0, 0], (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
                target = result[y0:y1, x0:x1]
                if portrait:
                    target[:] = np.maximum(np.clip(alpha, 0, 1), np.where(target > .98, target, 0))
                else:
                    np.maximum(target, np.clip(alpha, 0, 1), out=target)
            self._cache_key, self._cache_mask = key, result
            return result.copy()


class HairInpainter:
    """LaMa with overlapping 512px context windows and exact masked compositing.

    No whole-frame aspect distortion or nearest-neighbor upscaled repair. The
    full correction is cached independently of the strength slider. Windows
    read the original image and the complete mask, so a previous window cannot
    become a donor for a later window.
    """

    TILE = 512
    STRIDE = 384

    def __init__(self, models_dir: str | Path):
        self.model_path = Path(models_dir) / LAMA_FILENAME
        self._session = None
        self._output_name = None
        self._cache_key = None
        self._cache_result = None
        self._lock = threading.RLock()

    @property
    def available(self):
        return self.model_path.is_file() and importlib.util.find_spec("onnxruntime") is not None

    def _load_session(self):
        if self._session is None:
            session = _session(self.model_path)
            inputs = {value.name: value for value in session.get_inputs()}
            if (set(inputs) != {"image", "mask"} or
                    len(inputs["image"].shape) != 4 or inputs["image"].shape[1:] != [3, 512, 512] or
                    len(inputs["mask"].shape) != 4 or inputs["mask"].shape[1:] != [1, 512, 512] or
                    any(value.type != "tensor(float)" for value in inputs.values()) or
                    not session.get_outputs()):
                raise RuntimeError("Unexpected OpenCV Zoo LaMa 512px input contract.")
            self._output_name = session.get_outputs()[0].name
            self._session = session
        return self._session

    def _infer(self, rgb, mask):
        session = self._load_session()
        # Follow this particular OpenCV Zoo export: BGR /255 input, BGR
        # 0..255 output. MODNet, in contrast, consumes RGB normalized to -1..1.
        image = rgb[..., ::-1].astype(np.float32) * np.float32(.00392)
        image = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        hole = np.ascontiguousarray(mask[None, None], dtype=np.float32)
        raw = np.asarray(session.run([self._output_name], {"image": image, "mask": hole})[0])
        if raw.shape != (1, 3, 512, 512) or not np.isfinite(raw).all():
            raise RuntimeError("LaMa returned an invalid reconstruction.")
        return np.clip(raw[0].transpose(1, 2, 0)[..., ::-1], 0, 255)

    @staticmethod
    def _smooth_background(rgb, hole):
        """Fit a color field only when observed background verifies the fit.

        Uniform studio paper does not benefit from a generative guess: LaMa
        can hallucinate a dark/colored halo beside the hair. A verified smooth
        color field preserves its gradient. Textured windows use LaMa instead.
        """
        yy, xx = np.indices(hole.shape, dtype=np.float32)
        x, y = xx / max(1, hole.shape[1]-1)*2-1, yy / max(1, hole.shape[0]-1)*2-1
        basis = np.stack((np.ones_like(x), x, y, x*x, x*y, y*y), axis=2)
        valid = hole == 0
        rows = basis[valid]
        values = rgb[valid].astype(np.float32)
        if len(rows) < max(1000, hole.size*.15):
            return None
        sample = np.linspace(0, len(rows)-1, min(len(rows), 5000)).astype(int)
        rows, values = rows[sample], values[sample]
        coefficients, _, _, singular = np.linalg.lstsq(rows, values, rcond=None)
        if singular[-1] < singular[0] / 1000:
            return None
        # A few missed hair pixels must not bias an otherwise white/blue paper
        # field or force a generative repair. The final 97% check still rejects
        # textured backgrounds and substantial objects instead of hiding them.
        for _ in range(3):
            residual = np.sqrt(np.mean((rows @ coefficients-values)**2, axis=1))
            inliers = residual < max(3, min(8, float(np.median(residual))*3))
            if np.count_nonzero(inliers) < len(rows)*.7:
                return None
            coefficients = np.linalg.lstsq(rows[inliers], values[inliers], rcond=None)[0]
        error = np.sqrt(np.mean((rows @ coefficients-values)**2, axis=1))
        if np.quantile(error, .97) > 5:
            return None
        generated = basis @ coefficients
        return np.clip(generated, 0, 255).astype(np.float32)

    @classmethod
    def _origins(cls, lower, upper):
        # The first/last selected pixels have 64px context on each side.
        first = int(lower) - (cls.TILE-cls.STRIDE)//2
        return range(first, int(upper)+1, cls.STRIDE)

    @staticmethod
    def _background_color_guard(generated, rgb, hole):
        """Keep generated detail tied to colors actually visible behind hair.

        A large hidden foreground can make LaMa invent a green/dark halo even
        on a white wall. Multiscale normalized background samples constrain
        the low-frequency color while retaining bounded generated detail.
        """
        known = (hole == 0).astype(np.float32)
        colors = rgb.astype(np.float32)*known[..., None]
        guide = cv2.GaussianBlur(generated, (0, 0), 4)
        # Blend from coarse to fine continuously. Choosing the first eligible
        # radius creates visible rings where one radius switches to another.
        for sigma in (128, 64, 32, 16, 8):
            weight = cv2.GaussianBlur(known, (0, 0), sigma)
            numerator = cv2.GaussianBlur(colors, (0, 0), sigma)
            estimate = numerator / np.maximum(weight[..., None], 1e-6)
            blend = np.clip(weight/.15, 0, 1)
            blend = blend*blend*(3-2*blend)
            guide += (estimate-guide)*blend[..., None]
        detail = generated-cv2.GaussianBlur(generated, (0, 0), 4)
        return np.clip(guide+np.clip(detail, -10, 10), 0, 255)

    def _reconstruct(self, source, binary, context, use_smooth_background):
        # Tiny exterior gaps contain useful native background immediately
        # beside them. Continue that structure first; asking a general model
        # to hallucinate the whole hidden person can create colored speckles.
        local_colors = local_confidence = None
        selected = binary != 0
        if use_smooth_background:
            local_colors, local_confidence = continue_background(source, selected, context)
            remaining = binary.copy()
            remaining[selected] = (local_confidence < 1).astype(np.uint8)
            if not np.any(remaining):
                repair = source.copy()
                repair[selected] = np.clip(np.rint(local_colors), 0, 255).astype(np.uint8)
                return repair
            binary = remaining
        h, w = binary.shape
        yy, xx = np.nonzero(binary)
        x0, x1, y0, y1 = int(xx.min()), int(xx.max())+1, int(yy.min()), int(yy.max())+1
        # Accumulate only the selected bounding rectangle, not another full
        # high-resolution RGB float frame for a small crown correction.
        total = np.zeros((y1-y0, x1-x0, 3), np.float32)
        weight = np.zeros((y1-y0, x1-x0), np.float32)
        ramp = np.minimum(np.arange(self.TILE)+1, np.arange(self.TILE, 0, -1))
        ramp = np.minimum(ramp / 64., 1).astype(np.float32)
        window_weight = ramp[:, None] * ramp[None, :]
        for top in self._origins(y0, y1-1):
            for left in self._origins(x0, x1-1):
                right, bottom = left+self.TILE, top+self.TILE
                sx0, sy0, sx1, sy1 = max(0, left), max(0, top), min(w, right), min(h, bottom)
                local_mask = binary[sy0:sy1, sx0:sx1]
                if not np.any(local_mask):
                    continue
                borders = (sy0-top, bottom-sy1, sx0-left, right-sx1)
                patch = cv2.copyMakeBorder(source[sy0:sy1, sx0:sx1], *borders, cv2.BORDER_REFLECT_101)
                hole = cv2.copyMakeBorder(context[sy0:sy1, sx0:sx1], *borders, cv2.BORDER_REFLECT_101)
                generated = self._smooth_background(patch, hole) if use_smooth_background else None
                if generated is None:
                    generated = self._infer(patch, hole)
                    if use_smooth_background:
                        generated = self._background_color_guard(generated, patch, hole)
                dx0, dy0, dx1, dy1 = max(x0, sx0), max(y0, sy0), min(x1, sx1), min(y1, sy1)
                a, b = slice(dy0-top, dy1-top), slice(dx0-left, dx1-left)
                c, d = slice(dy0-y0, dy1-y0), slice(dx0-x0, dx1-x0)
                weights = window_weight[a, b] * binary[dy0:dy1, dx0:dx1]
                total[c, d] += generated[a, b] * weights[..., None]
                weight[c, d] += weights
        repair = source.copy()
        active = binary[y0:y1, x0:x1] != 0
        if np.any(weight[active] <= 0):
            raise RuntimeError("LaMa windows did not cover the selected hair pixels.")
        values = np.rint(total[active] / weight[active, None])
        repair[y0:y1, x0:x1][active] = np.clip(values, 0, 255).astype(np.uint8)
        if local_colors is not None:
            neural = repair[selected].astype(np.float32)
            blended = neural+(local_colors-neural)*local_confidence[:, None]
            repair[selected] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return repair

    def repair(self, rgb, removal_mask, strength=100, context_mask=None):
        source = _image(rgb)
        mask = _mask(removal_mask, source.shape[:2], "Hair removal mask")
        strength = float(strength)
        if not math.isfinite(strength) or not 0 <= strength <= 100:
            raise ValueError("Hair strength must be within 0..100")
        binary = (mask > .001).astype(np.uint8)
        if strength == 0 or not np.any(binary) or np.all(binary):
            return source.copy()
        # Hide the foreground from the reconstruction context, then retain it
        # unchanged in final compositing. Otherwise a general inpainter often
        # extends hair colors into the narrow hole, making a dark fuzzy halo.
        context = binary
        if context_mask is not None:
            context = np.maximum(binary, (_mask(context_mask, source.shape[:2], "Hair context mask") > .001).astype(np.uint8))
        key = (source.shape, context_mask is not None, hashlib.blake2b(memoryview(source), digest_size=16).digest(),
               hashlib.blake2b(memoryview(binary), digest_size=16).digest(),
               hashlib.blake2b(memoryview(context), digest_size=16).digest())
        with self._lock:
            if key != self._cache_key:
                repaired = self._reconstruct(source, binary, context, context_mask is not None)
                self._cache_key, self._cache_result = key, repaired
            result = source.copy()
            active = binary != 0
            original = source[active].astype(np.float32)
            alpha = mask[active, None] * np.float32(strength / 100)
            result[active] = np.clip(np.rint(original +
                (self._cache_result[active].astype(np.float32)-original)*alpha), 0, 255).astype(np.uint8)
            return result
