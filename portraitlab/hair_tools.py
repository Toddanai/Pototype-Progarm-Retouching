"""Local, user-guided stray-hair repair; no image or model is sent online.

This is classical ridge detection plus OpenCV inpainting, not a trained hair
model. Fine mode only searches the painted area; it cannot identify hair
semantically. Paint individual strands in ``all`` mode on busy backgrounds.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class HairSettings:
    """Width is maximum strand width at a 1400-pixel image long edge.

    ``fine`` selects narrow dark and bright ridges inside the painted zone.
    ``all`` repairs the entire painted zone, for a narrow manual stroke.
    Strength zero is exact identity. Skin protection blocks supplied skin-mask
    values above .05; disable deliberately to repair a strand over the skin.
    """
    strength: float = 0
    width: float = 4
    mode: str = "fine"
    protect_skin: bool = True

    def __post_init__(self):
        strength, width = float(self.strength), float(self.width)
        if not math.isfinite(strength) or not 0 <= strength <= 100:
            raise ValueError("Hair strength must be between 0 and 100")
        if not math.isfinite(width) or not 1 <= width <= 16:
            raise ValueError("Hair width must be between 1 and 16")
        if self.mode not in ("fine", "all"):
            raise ValueError("Hair mode must be fine or all")
        object.__setattr__(self, "strength", strength)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "protect_skin", bool(self.protect_skin))


def _mask(mask, shape, name):
    array = np.asarray(mask)
    if array.shape != shape or array.ndim != 2:
        raise ValueError(f"{name} must match image dimensions H x W")
    if not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
        raise ValueError(f"{name} values must be finite within 0..1")
    return np.ascontiguousarray(array, dtype=np.float32)


def _thin_ridges(gray: np.ndarray, width: float, selection: np.ndarray) -> np.ndarray:
    """Detect two-sided contrast rather than selecting one-sided hair edges."""
    radius = max(1, math.ceil(width / 2)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
    center = gray.astype(np.float32)
    padded = cv2.copyMakeBorder(center, radius, radius, radius, radius, cv2.BORDER_REFLECT_101)
    height, image_width = gray.shape
    response = np.zeros_like(center)
    # Comparing both sides rejects a broad head/background edge. Multiple
    # directions catch horizontal, vertical and oblique strands alike.
    for distance in range(1, radius + 1):
        for dx, dy in ((distance, 0), (0, distance), (distance, distance), (distance, -distance)):
            first = padded[radius + dy:radius + dy + height, radius + dx:radius + dx + image_width]
            second = padded[radius - dy:radius - dy + height, radius - dx:radius - dx + image_width]
            dark_pair = np.minimum(first - center, second - center)
            bright_pair = np.minimum(center - first, center - second)
            np.maximum(response, np.minimum(dark_pair, dark), out=response)
            np.maximum(response, np.minimum(bright_pair, bright), out=response)
    candidate = (response >= 4).astype(np.uint8)
    # A dense field of ridges is usually the hairstyle itself or textured
    # background, not isolated flyaways. Protect that mass and a small margin
    # before the painted mask can sever it into apparently isolated strands.
    density_size = max(9, round(5 * width) | 1)
    density = cv2.boxFilter(candidate.astype(np.float32), -1,
                            (density_size, density_size), normalize=True)
    dense = (density > .38).astype(np.uint8)
    protection_size = max(3, round(width) | 1)
    dense = cv2.dilate(dense, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                     (protection_size,) * 2))
    candidate[dense != 0] = 0
    # Detach wisps from the dense interior of the hairstyle. This is why the
    # painted zone should surround unwanted wisps rather than cover the head.
    candidate[selection <= .001] = 0
    # Reject tiny points, compact texture and thick features. Broad one-sided
    # boundaries have already been excluded by the paired-contrast test.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    kept = np.zeros_like(candidate)
    minimum_length = max(5, round(2.5 * width))
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        span = max(w, h)
        if span < minimum_length:
            continue
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == label)
        if len(xx) < minimum_length:
            continue
        coordinates = np.stack((xx, yy)).astype(np.float32)
        covariance = np.cov(coordinates)
        eigenvalues = np.linalg.eigvalsh(covariance)
        slender = (area / span <= width + 2 and
                   eigenvalues[-1] / max(.25, eigenvalues[0]) >= 2.5)
        # Crossing wisps join into a sparse network. Preserve such long,
        # low-occupancy components even when their combined PCA is round.
        network = span >= max(24, 8 * width) and area / (w * h) < .7
        if eigenvalues[-1] < 4 or not (slender or network):
            continue
        kept[y:y+h, x:x+w][labels[y:y+h, x:x+w] == label] = 1
    # Include antialiasing around the selected centerline. Still intersect this
    # with the painted zone after dilation; no brush-boundary spill is possible.
    expansion = max(1, math.ceil(width * .3))
    expanded = cv2.dilate(kept, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                       (2 * expansion + 1,) * 2))
    expanded[dense != 0] = 0
    return expanded


def clean_hair(rgb: np.ndarray, selected_mask: np.ndarray, settings: HairSettings,
               skin_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return repaired RGB plus actual soft repair mask (including strength).

    All input arrays stay unchanged. Pixels where returned mask is zero are
    byte-for-byte unchanged, including beyond the painted zone. Caller owns a
    separate per-photo hair selection; use mask_tools.apply_strokes on zeros.
    No selection or strength zero gives a fresh unchanged copy and zero mask.
    """
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("Image must be a uint8 RGB numpy array")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Image must have nonempty dimensions H x W x 3")
    if not isinstance(settings, HairSettings):
        raise TypeError("Hair settings must be HairSettings")
    source = np.ascontiguousarray(rgb)
    shape = source.shape[:2]
    selection = _mask(selected_mask, shape, "Hair selection").copy()
    if skin_mask is not None:
        skin = _mask(skin_mask, shape, "Skin mask")
        if settings.protect_skin:
            selection[skin > .05] = 0
    result = source.copy()
    actual = np.zeros(shape, np.float32)
    if settings.strength == 0 or not np.any(selection > .001):
        return result, actual
    # Width follows normalized brush geometry at preview and export sizes.
    effective_width = max(1.0, settings.width * max(shape) / 1400)
    padding = max(12, math.ceil(effective_width * 5))
    yy, xx = np.nonzero(selection > .001)
    x0, x1 = max(0, int(xx.min()) - padding), min(shape[1], int(xx.max()) + padding + 1)
    y0, y1 = max(0, int(yy.min()) - padding), min(shape[0], int(yy.max()) + padding + 1)
    crop = source[y0:y1, x0:x1]
    local = selection[y0:y1, x0:x1].copy()
    if settings.mode == "fine":
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        local *= _thin_ridges(gray, effective_width, local)
    binary = (local > .001).astype(np.uint8)
    if not np.any(binary) or np.all(binary):
        # Inpainting requires surrounding unselected source information.
        return result, actual
    radius = max(2.0, min(12.0, effective_width * 1.5 + 1))
    repaired = cv2.inpaint(crop, binary * 255, radius, cv2.INPAINT_TELEA)
    alpha = local * (settings.strength / 100)
    alpha[binary == 0] = 0
    blended = np.rint(crop.astype(np.float32) +
                      (repaired.astype(np.float32) - crop) * alpha[..., None])
    result[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    actual[y0:y1, x0:x1] = alpha
    return result, actual
