"""Select exterior frizz using semantic hair plus a learned portrait matte.

The parser locates the hairstyle, MODNet separates translucent outer strands,
and image ridges recover very faint strands. This does not select hairs on
skin; eyes, eyebrows, facial skin and substantial foreground objects are kept.
"""
from __future__ import annotations
import math
import cv2
import numpy as np

from .hair_auto import _image, _mask, _ellipse, _filled, _ridges
from .hair_segment import HairSegmenter


def _accessories(pixels, matte, hair, body, fwidth):
    """Protect colors that cannot be a hair/background antialias mixture."""
    background = pixels[matte < .003].astype(np.float32)
    hair_pixels = pixels[(hair != 0) & (body != 0)]
    if len(background) < 30 or len(hair_pixels) < 30:
        return np.zeros(matte.shape, np.uint8)
    background = background[np.linspace(0, len(background)-1, min(len(background), 4096)).astype(int)]
    # Deterministic small color clustering, including several backdrop colors.
    centers = [np.median(background, axis=0)]
    for _ in range(3):
        distances = np.min(np.sum((background[:, None]-np.array(centers)[None])**2, axis=2), axis=1)
        centers.append(background[int(np.argmax(distances))])
    centers = np.array(centers)
    for _ in range(5):
        labels = np.argmin(np.sum((background[:, None]-centers[None])**2, axis=2), axis=1)
        for i in range(len(centers)):
            if np.any(labels == i): centers[i] = background[labels == i].mean(axis=0)
    shades = np.percentile(hair_pixels, [5, 50, 95], axis=0)
    rgb = pixels.astype(np.float32)
    error = np.full(matte.shape, np.inf, np.float32)
    for backdrop in centers:
        delta = rgb-backdrop
        for shade in shades:
            direction = shade-backdrop
            fraction = np.clip(np.sum(delta*direction, axis=2) / max(1, float(np.sum(direction*direction))), 0, 1)
            residual = delta-fraction[..., None]*direction
            np.minimum(error, np.sum(residual*residual, axis=2), out=error)
    unusual = ((error > 25**2) & (matte > .04)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(unusual, 8)
    guard = np.zeros_like(unusual)
    distance = cv2.distanceTransform(1-body, cv2.DIST_L2, 5)
    thickness = cv2.distanceTransform(unusual, cv2.DIST_L2, 5)
    for label in range(1, count):
        component = labels == label
        if (stats[label, cv2.CC_STAT_AREA] >= max(9, fwidth*.015) and
                distance[component].min() <= max(3, fwidth*.012) and
                thickness[component].max() >= max(2, fwidth*.004)):
            guard[component] = 1
    return cv2.dilate(guard, _ellipse(max(2, fwidth*.006)))


class MatteHairDetector:
    def select(self, rgb, hair_probability, face_boxes=(), skin_mask=None, foreground_alpha=None):
        source = _image(rgb)
        shape = source.shape[:2]
        probability = _mask(hair_probability, shape, "Hair probability")
        alpha = _mask(foreground_alpha, shape, "Portrait alpha")
        skin = None if skin_mask is None else _mask(skin_mask, shape, "Skin mask")
        boxes = HairSegmenter._face_boxes(face_boxes)
        result = np.zeros(shape, np.uint8)
        face_guard = np.zeros(shape, np.uint8)
        for x, y, fw, fh in boxes:
            cv2.ellipse(face_guard, (round(x+fw*.5), round(y+fh*.53)),
                        (max(1, round(fw*.58)), max(1, round(fh*.61))),
                        0, 0, 360, 1, -1)
        for x, y, fw, fh in boxes:
            if min(fw, fh) < 30:
                continue
            x0, y0 = max(0, math.floor(x-fw*.9)), max(0, math.floor(y-fh*1.2))
            x1, y1 = min(shape[1], math.ceil(x+fw*1.9)), min(shape[0], math.ceil(y+fh*.48))
            if x1 <= x0 or y1 <= y0:
                continue
            # Analyze native head detail, with a bound for very large cameras.
            scale = min(1., 1600 / max(x1-x0, y1-y0))
            size = (max(1, round((x1-x0)*scale)), max(1, round((y1-y0)*scale)))
            pixels = cv2.resize(source[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
            prob = cv2.resize(probability[y0:y1, x0:x1], size, interpolation=cv2.INTER_LINEAR)
            matte = cv2.resize(alpha[y0:y1, x0:x1], size, interpolation=cv2.INTER_LINEAR)
            fwidth, fheight = fw*scale, fh*scale
            hair = ((prob > .55) & (matte > .90)).astype(np.uint8)
            if np.count_nonzero(hair) < fwidth*fheight*.035:
                continue
            # Opaque foreground defines the outline at a finer resolution than
            # the semantic parser. Opening rejects narrow protrusions; it keeps
            # the broad locks, tied hair and hands/books touching the crown.
            opaque = (matte >= .55).astype(np.uint8)
            opaque = cv2.morphologyEx(opaque, cv2.MORPH_OPEN, _ellipse(fwidth*.012))
            # Matting can make an opaque lock look translucent, particularly
            # beside colored clips. Keep broad image regions matching the
            # semantic hair palette instead of cutting into that real lock.
            colors = np.percentile(pixels[hair != 0], [10, 50, 90], axis=0)
            color_error = np.full(matte.shape, np.inf, np.float32)
            for color in colors:
                delta = pixels.astype(np.float32)-color
                np.minimum(color_error, np.sum(delta*delta, axis=2), out=color_error)
            solid = ((color_error < 28**2) & (prob > .18) & (matte > .08)).astype(np.uint8)
            solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, _ellipse(fwidth*.006))
            opaque |= solid
            opaque = _filled(opaque)
            opaque = (cv2.GaussianBlur(opaque.astype(np.float32), (0, 0), max(.8, fwidth*.005)) > .46).astype(np.uint8)
            # Only connected foreground containing substantial semantic hair
            # establishes this head's body. Other solid objects are guards too.
            count, labels, stats, _ = cv2.connectedComponentsWithStats(opaque, 8)
            body = np.zeros_like(opaque)
            for label in range(1, count):
                component = labels == label
                if np.count_nonzero(component & (hair != 0)) > fwidth*fheight*.02:
                    body[component] = 1
            if not np.any(body):
                continue
            # A portrait matte does not label clips or bows. Protect compact
            # colored/bright foreground patches that fall outside this head's
            # hair palette, including accessories the alpha model makes soft.
            accessories = _accessories(pixels, matte, hair, body, fwidth)
            distance = cv2.distanceTransform(1-body, cv2.DIST_L2, 5)
            # Semantic support restricts the head neighborhood. It does not
            # define the final outline or prevent a fine strand crossing it.
            semantic = (prob > .18).astype(np.uint8)
            near_hair = cv2.dilate(semantic, _ellipse(fwidth*.085)) != 0
            # A learned thin strand can extend well beyond the coarse parser.
            # Keep its whole connected length rather than repairing only its
            # root and leaving a detached tip suspended in the background.
            outer = (distance > 0) & (distance <= max(20, fwidth*.55))
            outer &= near_hair | (matte > .008)
            outer &= opaque == 0
            outer &= accessories == 0
            # A narrow top/side band avoids clothes, shoulders and lower locks.
            yy = np.indices(outer.shape)[0]
            outer &= yy < (y-y0)*scale + fheight*.42
            local_face = cv2.resize(face_guard[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST)
            outer &= local_face == 0
            if skin is not None:
                local_skin = cv2.resize(skin[y0:y1, x0:x1], size, interpolation=cv2.INTER_LINEAR)
                outer &= local_skin <= .05
            colors = np.percentile(pixels[(hair != 0) & (body != 0)], [10, 50, 90], axis=0)
            colors = np.vstack((colors, np.array([[245, 245, 240]])))
            ridge = _ridges(pixels, max(3, min(10, fwidth*.018)), colors)
            # Alpha connects complete fuzzy clusters. Ridge evidence adds only
            # faint attached strands, rather than a broad empty background band.
            support = ((matte > .008) | (ridge >= 2.5)).astype(np.uint8)
            candidates = support & outer.astype(np.uint8)
            candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, _ellipse(max(1, fwidth*.002)))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
            selected = np.zeros_like(candidates)
            for label in range(1, count):
                sx, sy, sw, sh, area = stats[label]
                if area < max(5, fwidth*.008) or max(sw, sh) < max(4, fwidth*.009):
                    continue
                comp = labels[sy:sy+sh, sx:sx+sw] == label
                dist = distance[sy:sy+sh, sx:sx+sw][comp]
                if dist.min() > max(8, fwidth*.035):
                    continue
                selected[sy:sy+sh, sx:sx+sw][comp] = 1
            # Capture the colored antialias fringe too. The opaque foreground
            # and facial guards remain exact exclusions after expansion.
            selected = cv2.dilate(selected, _ellipse(max(1, fwidth*.0035)))
            selected[~outer] = 0
            native = cv2.resize(selected, (x1-x0, y1-y0), interpolation=cv2.INTER_NEAREST)
            result[y0:y1, x0:x1] |= native
        result[face_guard != 0] = 0
        if skin is not None:
            result[skin > .05] = 0
        # A two-pixel transition inside the selected mask keeps a natural
        # antialiased outline while every zero-mask pixel stays unchanged.
        distance = cv2.distanceTransform(result, cv2.DIST_L2, 5)
        return np.minimum(distance / 2., 1).astype(np.float32)
