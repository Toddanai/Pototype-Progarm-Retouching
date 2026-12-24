"""Local, non-destructive portrait processing.

The fallback face detector and skin processing here are classical computer
vision, not a trained neural skin-retouching model. No images leave the PC.
All operations use the original RGB array supplied by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps


@dataclass(frozen=True)
class RetouchSettings:
    """Skin controls: 0..100. Exposure: -2..2 EV. Other controls: -100..100.

    skin_smooth preserves some fine texture while softening uneven detail.
    blemish gently reduces small dark/red outliers; it is not an AI spot healer.
    skin_tone evens local chroma without whitening or reshaping the face.
    skin_light raises selected-skin Lab L by at most 8, tapering highlights.
    skin_shadows raises local low-frequency skin deficits by at most 5 Lab L.
    Zero on every control is an exact identity operation.
    """

    skin_smooth: float = 0
    blemish: float = 0
    skin_tone: float = 0
    reference_style: float = 0
    exposure: float = 0
    contrast: float = 0
    warmth: float = 0
    saturation: float = 0
    skin_light: float = 0
    skin_shadows: float = 0

    def __post_init__(self):
        for field in fields(self):
            value = float(getattr(self, field.name))
            low, high = ((0, 100) if field.name.startswith("skin_") or field.name in ("blemish", "reference_style")
                         else (-2, 2) if field.name == "exposure" else (-100, 100))
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{field.name} must be between {low} and {high}")
            object.__setattr__(self, field.name, value)


@lru_cache(maxsize=1)
def load_reference_profile() -> dict:
    """Load the locally calibrated tone profile; contains no reference photos."""
    path = Path(__file__).resolve().parents[1] / "styles" / "reference_style.json"
    profile = json.loads(path.read_text(encoding="utf-8-sig"))
    knots = np.asarray(profile["luma_knots"], np.float32)
    delta = np.asarray(profile["luma_delta"], np.float32)
    shifts = np.asarray([profile["a_shift"], profile["b_shift"]], np.float32)
    if (len(knots) < 2 or knots.shape != delta.shape or not np.isfinite(knots).all()
            or not np.isfinite(delta).all() or not np.isfinite(shifts).all()
            or np.any(np.diff(knots) <= 0) or knots[0] != 0 or knots[-1] != 100
            or np.any(np.abs(delta) > 8) or np.any(np.abs(shifts) > 3)):
        raise ValueError("Invalid reference skin-tone profile")
    return profile


def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("Image must be a uint8 RGB numpy array")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Image must have nonempty dimensions H x W x 3")
    return np.ascontiguousarray(rgb)


@lru_cache(maxsize=1)
def _face_detector():
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        raise RuntimeError("Install OpenCV 4.x or add the optional YuNet face_detector.onnx model")
    detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    if detector.empty():
        raise RuntimeError("OpenCV face-detector data is missing; reinstall opencv-python-headless")
    return detector


@lru_cache(maxsize=1)
def _yunet_detector(model_path: str):
    # OpenCV's filename loader on Windows cannot reliably open Unicode paths.
    # Python handles the path; the buffer overload loads the same ONNX bytes.
    model = np.frombuffer(Path(model_path).read_bytes(), dtype=np.uint8)
    return cv2.FaceDetectorYN_create("onnx", model, np.empty(0, np.uint8),
                                     (320, 320), .85, .3, 5000)


def detect_skin_mask(rgb: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Return a feathered conservative face mask and boxes in original pixels.

    Eye/brow and mouth regions are protected. This frontal-face fallback can
    miss profiles and must not be treated as precise semantic skin segmentation.
    If no face is detected the mask is zero, so skin tools leave the image alone.
    """
    rgb = _validate_rgb(rgb)
    height, width = rgb.shape[:2]
    scale = min(1.0, 1400.0 / max(height, width))
    detection_image = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale)))) if scale < 1 else rgb
    gray = cv2.cvtColor(detection_image, cv2.COLOR_RGB2GRAY)
    minimum = max(28, round(min(gray.shape) * 0.035))
    model_path = Path(__file__).resolve().parent.parent / "models" / "face_detector.onnx"
    if model_path.is_file() and hasattr(cv2, "FaceDetectorYN_create"):
        detector = _yunet_detector(str(model_path))
        detector.setInputSize((detection_image.shape[1], detection_image.shape[0]))
        _, faces = detector.detect(cv2.cvtColor(detection_image, cv2.COLOR_RGB2BGR))
        if (faces is None or not len(faces)) and max(detection_image.shape[:2]) > 800:
            # YuNet can miss a large close-up at 1400 yet detect it confidently
            # at 800. Retry only an empty result, keeping the same .85 threshold.
            # Update scale as well: retry coordinates belong to this new image.
            scale = 800.0 / max(height, width)
            detection_image = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))))
            detector.setInputSize((detection_image.shape[1], detection_image.shape[0]))
            _, faces = detector.detect(cv2.cvtColor(detection_image, cv2.COLOR_RGB2BGR))
        detected = [] if faces is None else faces[:, :4]
    else:
        detected = _face_detector().detectMultiScale(gray, scaleFactor=1.12, minNeighbors=6, minSize=(minimum, minimum))
    boxes = []
    mask = np.zeros((height, width), np.float32)
    for raw_box in detected:
        x, y, w, h = (int(round(float(v) / scale)) for v in raw_box)
        x, y = max(0, x), max(0, y)
        w, h = min(w, width - x), min(h, height - y)
        if w < 8 or h < 8:
            continue
        boxes.append((x, y, w, h))
        # Feather locally so unrelated pixels, clothes and backgrounds stay exact.
        face_mask = np.zeros((h, w), np.float32)
        cv2.ellipse(face_mask, (round(w * .50), round(h * .55)),
                    (max(1, round(w * .43)), max(1, round(h * .43))), 0, 0, 360, 1.0, -1)
        sigma = max(1.0, w * .025)
        face_mask = cv2.GaussianBlur(face_mask, (0, 0), sigma)
        # Exclusions are applied after feathering: their interiors remain zero.
        for cx in (.31, .69):
            cv2.ellipse(face_mask, (round(w * cx), round(h * .40)),
                        (max(1, round(w * .19)), max(1, round(h * .125))), 0, 0, 360, 0.0, -1)
        cv2.ellipse(face_mask, (round(w * .50), round(h * .76)),
                    (max(1, round(w * .27)), max(1, round(h * .12))), 0, 0, 360, 0.0, -1)
        # Feather the *outside* of protected areas without allowing edits inside.
        protected = face_mask > 0
        face_mask = cv2.GaussianBlur(face_mask, (0, 0), max(.6, sigma * .4))
        face_mask[~protected] = 0
        np.maximum(mask[y:y+h, x:x+w], face_mask, out=mask[y:y+h, x:x+w])
    return np.clip(mask, 0, 1), boxes


def _skin_adjust(rgb: np.ndarray, settings: RetouchSettings, mask: np.ndarray) -> np.ndarray:
    yy, xx = np.nonzero(mask > .0001)
    if not len(xx):
        return rgb.copy()
    # Work on one padded region, with effects blended only under the mask.
    height, width = mask.shape
    spatial_scale = max(1.0, max(height, width) / 1400.0)
    padding = round(20 * spatial_scale)
    shadow_scale = max(height, width) / 1400.0
    shadow_sigma = max(1.0, 20 * shadow_scale)
    if settings.skin_shadows:
        padding = max(padding, math.ceil(3 * shadow_sigma))
    x0, x1 = max(0, int(xx.min()) - padding), min(width, int(xx.max()) + padding + 1)
    y0, y1 = max(0, int(yy.min()) - padding), min(height, int(yy.max()) + padding + 1)
    crop = rgb[y0:y1, x0:x1]
    original = crop.astype(np.float32)
    working = original.copy()
    if settings.blemish:
        median_kernel = max(3, 2 * round(2 * spatial_scale) + 1)
        median = cv2.medianBlur(crop, median_kernel).astype(np.float32)
        luminance = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        median_luminance = cv2.cvtColor(median.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        dark_spot = np.clip((median_luminance - luminance - 4) / 20, 0, 1)
        red_spot = np.clip(((original[..., 0] - original[..., 1]) -
                           (median[..., 0] - median[..., 1]) - 5) / 25, 0, 1)
        strength = np.maximum(dark_spot, red_spot)[..., None] * (settings.blemish / 100) * .65
        working += (median - working) * strength
    if settings.skin_smooth:
        current = np.clip(working, 0, 255).astype(np.uint8)
        diameter = max(5, round(9 * spatial_scale) | 1)
        edge_aware = cv2.bilateralFilter(current, diameter, 32, 6 * spatial_scale).astype(np.float32)
        fine_texture = working - cv2.GaussianBlur(working, (0, 0), .9 * spatial_scale)
        target = np.clip(edge_aware + fine_texture * .32, 0, 255)
        working += (target - working) * (settings.skin_smooth / 100) * .85
    if settings.skin_tone or settings.reference_style or settings.skin_light or settings.skin_shadows:
        lab = cv2.cvtColor(np.clip(working / 255, 0, 1), cv2.COLOR_RGB2LAB)
        lab_changed = bool(settings.skin_tone or settings.reference_style)
        if settings.skin_tone:
            # Normalize by skin coverage so neighboring clothing and lip colors
            # do not leak into the selected skin through the chroma blur.
            weights = mask[y0:y1, x0:x1]
            weight_sum = cv2.GaussianBlur(weights, (0, 0), 8 * spatial_scale)
            chroma = cv2.GaussianBlur(lab[..., 1:] * weights[..., None], (0, 0), 8 * spatial_scale)
            chroma /= np.maximum(weight_sum[..., None], 1e-6)
            lab[..., 1:] += (chroma - lab[..., 1:]) * (settings.skin_tone / 100) * .4
        if settings.reference_style:
            profile = load_reference_profile()
            amount = settings.reference_style / 100
            lab[..., 0] = np.clip(lab[..., 0] + amount * np.interp(lab[..., 0], profile["luma_knots"], profile["luma_delta"]), 0, 100)
            lab[..., 1] += amount * float(profile["a_shift"])
            lab[..., 2] += amount * float(profile["b_shift"])
        if settings.skin_shadows:
            weights = mask[y0:y1, x0:x1]
            lightness = lab[..., 0]
            def skin_average(sigma):
                coverage = cv2.GaussianBlur(weights, (0, 0), sigma)
                total = cv2.GaussianBlur(lightness * weights, (0, 0), sigma)
                return total / np.maximum(coverage, 1e-6)
            local_base = skin_average(shadow_sigma)
            local_detail = skin_average(max(.6, 3 * shadow_scale))
            deficit = np.maximum(local_base - local_detail - .35, 0)
            lift = np.minimum(deficit * .65, 5) * (settings.skin_shadows / 100)
            lift = np.minimum(lift, 100 - lightness)
            if np.any(lift[weights > .0001] > 1e-5):
                lab[..., 0] += lift
                lab_changed = True
        if settings.skin_light:
            highlight_room = np.clip((100 - lab[..., 0]) / 40, 0, 1)
            lift = 8 * (settings.skin_light / 100) * highlight_room
            lab[..., 0] = np.clip(lab[..., 0] + lift, 0, 100)
            lab_changed = True
        if lab_changed:
            working = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255
    alpha = mask[y0:y1, x0:x1, None]
    blended = original + (working - original) * alpha
    result = rgb.copy()
    result[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return result


def process(rgb: np.ndarray, settings: RetouchSettings,
            skin_mask: np.ndarray | None = None) -> np.ndarray:
    """Render once from original RGB pixels; input pixels are never modified.

    Skin controls require a face or an explicit 0..1 skin mask. Global controls
    apply to the entire photograph. Returned dimensions always match the input.
    """
    rgb = _validate_rgb(rgb)
    if not isinstance(settings, RetouchSettings):
        raise TypeError("settings must be RetouchSettings")
    if not any(float(getattr(settings, f.name)) for f in fields(settings)):
        return rgb.copy()
    result = rgb
    if (settings.skin_smooth or settings.blemish or settings.skin_tone or settings.reference_style
            or settings.skin_light or settings.skin_shadows):
        if skin_mask is None:
            skin_mask, _ = detect_skin_mask(rgb)
        skin_mask = np.asarray(skin_mask, dtype=np.float32)
        if skin_mask.shape != rgb.shape[:2] or not np.isfinite(skin_mask).all():
            raise ValueError("Skin mask must be a finite H x W array matching the image")
        result = _skin_adjust(rgb, settings, np.clip(skin_mask, 0, 1))
    if not any((settings.exposure, settings.contrast, settings.warmth, settings.saturation)):
        return result.copy()
    pixels = result.astype(np.float32) / 255
    if settings.exposure:
        linear = np.where(pixels <= .04045, pixels / 12.92, ((pixels + .055) / 1.055) ** 2.4)
        linear = np.clip(linear * (2.0 ** settings.exposure), 0, 1)
        pixels = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    if settings.contrast:
        pixels = (pixels - .5) * (1 + settings.contrast * .007) + .5
    if settings.warmth:
        amount = settings.warmth / 100
        pixels *= np.array([1 + amount * .13, 1 + amount * .015, 1 - amount * .13], np.float32)
    if settings.saturation:
        luminance = np.sum(pixels * np.array([.2126, .7152, .0722], np.float32), axis=2, keepdims=True)
        pixels = luminance + (pixels - luminance) * (1 + settings.saturation / 100)
    return np.clip(np.rint(pixels * 255), 0, 255).astype(np.uint8)


def load_image(path: str | os.PathLike) -> tuple[np.ndarray, dict]:
    """Read a photograph, apply EXIF orientation once, return RGB and metadata.

    Embedded ICC profiles are converted to sRGB for consistent display/model
    processing; exports carry the working sRGB profile. Alpha is composited onto white;
    this app's portrait working format and exports are opaque RGB.
    """
    source = Path(path).resolve()
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened)
        exif = image.getexif()
        exif.pop(274, None)
        icc = opened.info.get("icc_profile")
        if icc:
            try:
                target_profile = ImageCms.createProfile("sRGB")
                alpha = image.convert("RGBA").getchannel("A") if ("A" in image.getbands() or "transparency" in image.info) else None
                color_image = image.convert("RGB") if image.mode in ("RGBA", "P", "LA") else image
                image = ImageCms.profileToProfile(color_image, ImageCms.ImageCmsProfile(io.BytesIO(icc)), target_profile, outputMode="RGB")
                if alpha is not None:
                    image.putalpha(alpha)
                icc = ImageCms.ImageCmsProfile(target_profile).tobytes()
            except (ValueError, OSError, ImageCms.PyCMSError):
                image = image.convert("RGB")
                icc = None  # Invalid/nonmatching profiles cannot describe RGB.
        if "A" in image.getbands() or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
        if not icc:
            icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        if 40962 in exif:
            exif[40962] = image.width
        if 40963 in exif:
            exif[40963] = image.height
        metadata = {"source_path": str(source), "icc_profile": icc,
                    "exif": exif.tobytes() if len(exif) else b"",
                    "dpi": opened.info.get("dpi"), "source_format": opened.format}
        return np.asarray(image, dtype=np.uint8).copy(), metadata


def save_image(path: str | os.PathLike, rgb: np.ndarray, metadata: dict | None = None,
               *, overwrite: bool = False, quality: int = 95) -> Path:
    """Atomically export JPEG/PNG at original pixel dimensions with ICC/EXIF.

    Existing files (including the source) require overwrite=True explicitly.
    The caller should choose a new output filename for non-destructive use.
    """
    rgb = _validate_rgb(rgb)
    destination = Path(path).resolve()
    suffix = destination.suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png"):
        raise ValueError("Export filename must end with .jpg, .jpeg or .png")
    if not 1 <= int(quality) <= 100:
        raise ValueError("JPEG quality must be between 1 and 100")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"An image already exists at {destination}")
    metadata = metadata or {}
    if not overwrite and metadata.get("source_path") and Path(metadata["source_path"]).resolve() == destination:
        raise FileExistsError("Choose a new filename to keep your original photograph")
    destination.parent.mkdir(parents=True, exist_ok=True)
    options = {}
    for key in ("icc_profile", "exif", "dpi"):
        if metadata.get(key):
            options[key] = metadata[key]
    if suffix in (".jpg", ".jpeg"):
        options.update(quality=int(quality), subsampling=0)
    temp_path = None
    try:
        handle, temp_name = tempfile.mkstemp(prefix=".portraitlab-", suffix=suffix, dir=destination.parent)
        os.close(handle)
        temp_path = Path(temp_name)
        Image.fromarray(rgb).save(temp_path, **options)
        if overwrite:
            os.replace(temp_path, destination)
        else:
            # Windows rename refuses to replace; hard-link gives the same
            # exclusive-create behavior on platforms that replace on rename.
            if os.name == "nt":
                os.rename(temp_path, destination)
            else:
                os.link(temp_path, destination)
                temp_path.unlink()
        return destination
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
