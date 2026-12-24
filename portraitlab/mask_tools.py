"""Per-photo skin-mask corrections reusable at preview and export resolution."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Iterable
import numpy as np


@dataclass(frozen=True)
class MaskStroke:
    """Points use normalized image edges; radius is a fraction of max(H,W)."""
    points: tuple[tuple[float, float], ...]
    radius: float
    erase: bool = False
    opacity: float = 1.0
    hardness: float = .55

    def __post_init__(self):
        points = []
        for point in self.points:
            if len(point) != 2:
                raise ValueError("Mask stroke points require x and y")
            x, y = float(point[0]), float(point[1])
            if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Mask stroke points must be finite within 0..1")
            points.append((x, y))
        radius, opacity, hardness = float(self.radius), float(self.opacity), float(self.hardness)
        if not math.isfinite(radius) or not 0 < radius <= 1:
            raise ValueError("Mask stroke radius must be within (0,1]")
        if not math.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("Mask stroke opacity must be within 0..1")
        if not math.isfinite(hardness) or not 0 <= hardness <= 1:
            raise ValueError("Mask stroke hardness must be within 0..1")
        object.__setattr__(self, "points", tuple(points))
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "opacity", opacity)
        object.__setattr__(self, "hardness", hardness)
        object.__setattr__(self, "erase", bool(self.erase))


def _segment_coverage(coverage, origin, start, end, radius, hardness):
    ox, oy = origin
    height, width = coverage.shape
    x0, y0 = start
    x1, y1 = end
    left = max(0, math.floor(min(x0, x1) - radius) - ox)
    top = max(0, math.floor(min(y0, y1) - radius) - oy)
    right = min(width, math.ceil(max(x0, x1) + radius) - ox)
    bottom = min(height, math.ceil(max(y0, y1) + radius) - oy)
    if right <= left or bottom <= top:
        return
    px = (np.arange(left, right, dtype=np.float32) + ox + .5)[None, :]
    py = (np.arange(top, bottom, dtype=np.float32) + oy + .5)[:, None]
    vx, vy = x1 - x0, y1 - y0
    length_squared = vx * vx + vy * vy
    if length_squared > 1e-12:
        projection = np.clip(((px - x0) * vx + (py - y0) * vy) / length_squared, 0, 1)
        distance_squared = (px - (x0 + projection * vx)) ** 2 + (py - (y0 + projection * vy)) ** 2
    else:
        distance_squared = (px - x0) ** 2 + (py - y0) ** 2
    distance = np.sqrt(distance_squared)
    if hardness >= 1:
        alpha = (distance < radius).astype(np.float32)
    else:
        inner = radius * hardness
        feather = np.clip((distance - inner) / (radius - inner), 0, 1)
        alpha = 1 - feather * feather * (3 - 2 * feather)
        alpha[distance >= radius] = 0
    local = coverage[top:bottom, left:right]
    np.maximum(local, alpha, out=local)


def apply_strokes(base_mask: np.ndarray, strokes: Iterable[MaskStroke]) -> np.ndarray:
    """Add/erase selection without modifying the source or accumulating per event."""
    base = np.asarray(base_mask)
    if base.ndim != 2 or not base.size:
        raise ValueError("Manual mask must be nonempty H x W")
    if not np.isfinite(base).all() or float(base.min()) < 0 or float(base.max()) > 1:
        raise ValueError("Manual mask values must be finite within 0..1")
    result = base.astype(np.float32, copy=True)
    height, width = result.shape
    for stroke in strokes:
        if not isinstance(stroke, MaskStroke):
            raise TypeError("Manual edits must be MaskStroke objects")
        if not stroke.points or stroke.opacity == 0:
            continue
        radius = stroke.radius * max(height, width)
        points = tuple((x * width, y * height) for x, y in stroke.points)
        left = max(0, math.floor(min(p[0] for p in points) - radius))
        top = max(0, math.floor(min(p[1] for p in points) - radius))
        right = min(width, math.ceil(max(p[0] for p in points) + radius))
        bottom = min(height, math.ceil(max(p[1] for p in points) + radius))
        if right <= left or bottom <= top:
            continue
        coverage = np.zeros((bottom - top, right - left), np.float32)
        segments = ((points[0], points[0]),) if len(points) == 1 else zip(points[:-1], points[1:])
        for start, end in segments:
            _segment_coverage(coverage, (left, top), start, end, radius, stroke.hardness)
        coverage *= stroke.opacity
        target = result[top:bottom, left:right]
        if stroke.erase:
            target *= 1 - coverage
            target[coverage >= 1] = 0
        else:
            target += (1 - target) * coverage
            target[coverage >= 1] = 1
    return result
