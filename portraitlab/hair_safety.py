"""Shared, non-overridable subject exclusion for both hair tools.

The mask is conservative: uncertain subject pixels are retained. It is built
from the original photograph and cannot be weakened by a brush, a skin-mask
edit, an old preset, an inpainting model or the hair strength slider.
"""
from __future__ import annotations
import math
import cv2
import numpy as np
from .hair_auto import _image, _mask, _ellipse, _filled
from .hair_segment import HairSegmenter


def subject_guard(rgb, probability, alpha, boxes=(), skin=None):
    source = _image(rgb)
    shape = source.shape[:2]
    probability = _mask(probability, shape, "Hair probability")
    alpha = _mask(alpha, shape, "Portrait alpha")
    boxes = HairSegmenter._face_boxes(boxes)
    if not boxes:
        # Without an anchored portrait, neither tool may guess where the
        # subject ends. Painting does not override this exclusion.
        return np.ones(shape, bool)
    face_width = min(box[2] for box in boxes)
    radius = max(1, min(4, round(face_width*.004)))
    opaque = (alpha >= .50).astype(np.uint8)
    opaque = cv2.morphologyEx(opaque, cv2.MORPH_OPEN, _ellipse(radius))
    # Opaque locks can be underestimated by matting. Broad regions matching
    # the semantic hair palette remain part of the subject even in that case.
    samples = source[(probability > .65) & (alpha > .85)]
    if len(samples) >= 30:
        shades = np.percentile(samples, [10, 50, 90], axis=0)
        error = np.full(shape, np.inf, np.float32)
        for shade in shades:
            difference = source.astype(np.float32)-shade
            np.minimum(error, np.sum(difference*difference, axis=2), out=error)
        solid = ((error < 30**2) & (probability > .12) & (alpha > .06)).astype(np.uint8)
        solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, _ellipse(max(2, radius)))
        opaque |= solid
    opaque = _filled(opaque)
    # Restore a safety margin after opening: never use an eroded silhouette
    # directly as permission to erase along the real hairstyle outline.
    # The matte is inferred at a lower resolution. Preserve a margin for its
    # boundary uncertainty as well as the opening radius, rather than treating
    # a one-pixel model edge as the exact photographic silhouette.
    margin=max(radius+1,3,math.ceil(min(face_width*.015,max(shape)*.004)))
    guard = cv2.dilate(opaque, _ellipse(margin))
    if skin is not None:
        supplied = (_mask(skin, shape, "Skin mask") > .025).astype(np.uint8)
        guard |= cv2.dilate(supplied, _ellipse(max(2, radius)))
    for x,y,w,h in boxes:
        cv2.ellipse(guard, (round(x+w*.5), round(y+h*.53)),
                    (max(1,round(w*.62)),max(1,round(h*.64))),0,0,360,1,-1)
    return guard != 0


def constrain_hair_mask(mask, guard, search_area=None):
    result = _mask(mask, guard.shape, "Hair removal mask").copy()
    result[np.asarray(guard, dtype=bool)] = 0
    if search_area is not None:
        result[np.asarray(search_area) <= 0] = 0
    return result


def composite_hair(base, proposed, mask, guard):
    """Final write barrier, including against a faulty reconstruction backend."""
    source = _image(base)
    edited = _image(proposed)
    if source.shape != edited.shape:
        raise ValueError("Hair reconstruction dimensions must match the original")
    allowed = (constrain_hair_mask(mask, guard) > .001)
    result = source.copy()
    result[allowed] = edited[allowed]
    return result
