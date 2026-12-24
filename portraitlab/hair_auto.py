"""Conservative automatic cleanup of flyaways outside a semantic hairstyle.

The pretrained face parser supplies ``hair_probability``. This module uses that
main-hair body and detected face locations as spatial evidence, then looks for
thin, two-sided image ridges outside the body. It does not erase the semantic
hair mask, reshape a hairstyle, or need painted image coordinates.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _image(rgb: np.ndarray) -> np.ndarray:
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or
            rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("Image must be a nonempty uint8 RGB array")
    return np.ascontiguousarray(rgb)


def _mask(value, shape, name: str) -> np.ndarray:
    value = np.asarray(value)
    if (value.ndim != 2 or value.shape != shape or
            not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1)):
        raise ValueError(f"{name} must match H x W and contain finite values within 0..1")
    return np.ascontiguousarray(value, dtype=np.float32)


def _ellipse(radius: float) -> np.ndarray:
    radius = max(1, round(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _filled(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled


def _ridges(rgb: np.ndarray, maximum_width: float, hair_colors=None) -> np.ndarray:
    """Two-sided luminance contrast rejects a broad hair/background edge.

    Similar opposite background samples also reject many multicolor background
    edges. Multiple distances allow both faint one-pixel strands and thicker
    flyaways; semantic and attachment tests provide the hair-specific evidence.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    radius = max(2, math.ceil(maximum_width / 2) + 1)
    padding = cv2.copyMakeBorder(gray, radius, radius, radius, radius,
                                cv2.BORDER_REFLECT_101)
    color = rgb.astype(np.float32)
    color_padding = cv2.copyMakeBorder(color, radius, radius, radius, radius,
                                      cv2.BORDER_REFLECT_101)
    height, width = gray.shape
    response = np.zeros_like(gray)
    fine_response = np.zeros_like(gray)
    for distance in range(1, radius + 1):
        for dx, dy in ((distance, 0), (0, distance),
                       (distance, distance), (distance, -distance)):
            first = padding[radius+dy:radius+dy+height, radius+dx:radius+dx+width]
            second = padding[radius-dy:radius-dy+height, radius-dx:radius-dx+width]
            difference = np.abs(first - second)
            dark = np.minimum(first - gray, second - gray)
            light = np.minimum(gray - first, gray - second)
            contrast = np.maximum(dark, light)
            # A one-sided object or a background color transition has opposing
            # samples that disagree more than a fine strand's local background.
            valid = difference <= np.maximum(9.0, contrast * .8)
            if hair_colors is not None:
                color_first = color_padding[radius+dy:radius+dy+height,
                                            radius+dx:radius+dx+width]
                color_second = color_padding[radius-dy:radius-dy+height,
                                             radius-dx:radius-dx+width]
                background = (color_first + color_second)*.5
                delta = color-background
                magnitude = np.sum(delta*delta, axis=2)
                compatible = np.zeros(gray.shape, bool)
                for hair_color in hair_colors:
                    expected = hair_color-background
                    product = np.sum(delta*expected, axis=2)
                    expected_magnitude = np.sum(expected*expected, axis=2)
                    # An antialiased strand moves its local background toward
                    # a hairstyle shade or a neutral specular highlight. A
                    # saturated leaf/painted backdrop line generally does not.
                    compatible |= ((product > 0) &
                                   (product*product >= .78*magnitude*expected_magnitude))
                color_difference = np.linalg.norm(color_first-color_second, axis=2)
                valid &= compatible & (color_difference <= np.maximum(16, contrast*1.65))
            directional = np.where(valid, contrast, 0)
            np.maximum(response, directional, out=response)
            if distance <= 2:
                np.maximum(fine_response, directional, out=fine_response)
    # Blurred leaves and painted backdrop motifs can form broad intensity
    # peaks. A fine hair has substantial contrast already within two pixels;
    # a broad smooth background feature only responds at the largest radius.
    response[(fine_response < np.maximum(2.5, response*.38)) & (response < 12)] = 0
    return response


class AutoHairDetector:
    """Select fine outer flyaways without user paint.

    With no detected face or no substantial semantic hair body, selection is
    empty. Faces, supplied skin, the main hairstyle and areas below the upper
    cheeks are protected. Probability is semantic support, not a calibrated
    confidence value. The returned mask marks actual thin removal pixels.
    """

    def select(self, rgb: np.ndarray, hair_probability: np.ndarray,
               face_boxes=(), skin_mask: np.ndarray | None = None) -> np.ndarray:
        source = _image(rgb)
        shape = source.shape[:2]
        probability = _mask(hair_probability, shape, "Hair probability")
        skin = None if skin_mask is None else _mask(skin_mask, shape, "Skin mask")
        original_skin = skin
        boxes = []
        for box in face_boxes:
            if len(box) < 4 or not all(math.isfinite(float(v)) for v in box[:4]):
                raise ValueError("Face boxes must contain finite x, y, width, height")
            x, y, width, height = map(float, box[:4])
            if width > 0 and height > 0:
                boxes.append((x, y, width, height))
        empty = np.zeros(shape, np.float32)
        if not boxes or not np.any(probability >= .45):
            return empty

        # A fixed analysis scale gives preview/export the same strand-width
        # interpretation and bounds work on high-resolution camera originals.
        scale = min(1.0, 1400.0 / max(shape))
        work_shape = (max(1, round(shape[1] * scale)), max(1, round(shape[0] * scale)))
        if scale < 1:
            source = cv2.resize(source, work_shape, interpolation=cv2.INTER_AREA)
            probability = cv2.resize(probability, work_shape, interpolation=cv2.INTER_AREA)
            if skin is not None:
                skin = cv2.resize(skin, work_shape, interpolation=cv2.INTER_AREA)
        height, width = source.shape[:2]
        selected = np.zeros((height, width), np.uint8)
        protected_faces = np.zeros((height, width), np.uint8)
        for fx, fy, fw, fh in boxes:
            fx, fy, fw, fh = fx*scale, fy*scale, fw*scale, fh*scale
            if fw < 18 or fh < 18:
                continue
            # Keep the entire face, including eyebrows/eyes, outside repair.
            cv2.ellipse(protected_faces, (round(fx+fw*.5), round(fy+fh*.53)),
                        (max(1, round(fw*.58)), max(1, round(fh*.61))),
                        0, 0, 360, 1, cv2.FILLED)
            x0, x1 = max(0, math.floor(fx-fw*.9)), min(width, math.ceil(fx+fw*1.9))
            y0, y1 = max(0, math.floor(fy-fh*1.1)), min(height, math.ceil(fy+fh*.53))
            if x1 <= x0 or y1 <= y0:
                continue
            local_prob = probability[y0:y1, x0:x1]
            semantic = (local_prob >= .65).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(semantic, 8)
            # Only a substantial component in the head region can establish
            # the main hairstyle. Isolated model speckles cannot start repairs.
            main_label, main_area = 0, 0
            for label in range(1, count):
                sx, sy, sw, sh, area = stats[label]
                if area < fw * fh * .035 or sw < fw*.2 or sh < fh*.1:
                    continue
                if area > main_area:
                    main_label, main_area = label, area
            if not main_label:
                continue
            body = (labels == main_label).astype(np.uint8)
            body = _filled(body)
            body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, _ellipse(fw*.012))
            # Opening trims semantic thin appendages but keeps a substantial
            # ponytail/lock. Filling protects any interior hairstyle texture.
            body = cv2.morphologyEx(body, cv2.MORPH_OPEN, _ellipse(fw*.04))
            body = _filled(body)
            if not np.any(body):
                continue
            body = cv2.dilate(body, _ellipse(max(1, fw*.004)))
            other_bodies = np.zeros_like(body)
            for label in range(1, count):
                if label == main_label:
                    continue
                sx, sy, sw, sh, area = stats[label]
                if area >= fw*fh*.012 and sw >= fw*.08 and sh >= fh*.06:
                    # A second person's hairstyle or a detached ponytail is
                    # not a removable strand merely because it is near this
                    # face's largest hair component.
                    component = (labels == label).astype(np.uint8)
                    other_bodies |= _filled(component)
            other_bodies = cv2.dilate(other_bodies, _ellipse(max(1, fw*.006)))
            distance = cv2.distanceTransform(1-body, cv2.DIST_L2, 5)
            outer = (distance > 0) & (distance <= max(10, fw*.32))
            outer &= other_bodies == 0
            if skin is not None:
                outer &= skin[y0:y1, x0:x1] <= .05
            outer &= protected_faces[y0:y1, x0:x1] == 0
            local_rgb = source[y0:y1, x0:x1]
            # Fine wisps on a smooth studio backdrop are visually separable.
            # On a busy colored backdrop, require semantic support as well;
            # a nearby painted leaf or an unrecognized bun must not be erased
            # simply because its edges look like narrow lines.
            background_sample = ((local_prob < .05) & (distance > 0) &
                                 (protected_faces[y0:y1, x0:x1] == 0) &
                                 (np.indices(outer.shape)[0] < fy-y0))
            background_pixels = cv2.GaussianBlur(local_rgb, (0, 0), max(2, fw*.015))[
                background_sample]
            busy_background = (len(background_pixels) > 100 and
                               float(background_pixels.std(axis=0).mean()) > 14)
            if busy_background:
                outer &= (local_prob >= .16) & (distance <= max(8, fw*.16))
                body_rows, body_columns = np.nonzero(body)
                # Side locks and an unparsed ponytail can share colors with a
                # patterned backdrop. In that ambiguous case repair only the
                # crown above the main head mass, leaving the sides intact.
                crown_limit = float(np.quantile(body_rows, .05)) + fh*.10
                outer &= np.indices(outer.shape)[0] <= crown_limit
            strand_width = max(2, min(7, fw*.019))
            hair_pixels = local_rgb[(local_prob >= .65) & (body != 0)]
            if hair_pixels.shape[0] < 20:
                continue
            hair_colors = np.percentile(hair_pixels, [10, 50, 90], axis=0)
            # A parser can miss a detached bun or ponytail. Protect broad
            # regions sharing the hairstyle's colors even without semantic
            # support; opening rejects individual fine strands from this guard.
            color_difference = local_rgb.astype(np.float32)[..., None, :] - hair_colors
            hair_like = (np.min(np.sum(color_difference*color_difference, axis=3), axis=2) <= 26**2).astype(np.uint8)
            solid_hair = cv2.morphologyEx(hair_like, cv2.MORPH_OPEN,
                                         _ellipse(max(2, fw*.018)))
            solid_hair = cv2.dilate(solid_hair, _ellipse(max(1, fw*.004)))
            outer &= solid_hair == 0
            hair_colors = np.vstack((hair_colors, np.array([[245, 245, 240]])))
            response = _ridges(local_rgb, strand_width, hair_colors)
            # Dense ridges are the hairstyle surface, even where a coarse
            # semantic boundary falls short. Keep that mass and its immediate
            # outline; isolated/crossing wisps remain sparse in this window.
            ridges = (response >= 3.0).astype(np.uint8)
            density_size = max(15, round(fw*.11) | 1)
            density = cv2.boxFilter(ridges.astype(np.float32), -1,
                                    (density_size, density_size), normalize=True)
            dense = cv2.dilate((density > .46).astype(np.uint8),
                               _ellipse(max(1, fw*.007)))
            guard = body | dense | solid_hair
            _, guard_labels = cv2.connectedComponents(guard, 8)
            body_labels = np.unique(guard_labels[body != 0])
            guard = np.isin(guard_labels, body_labels[body_labels != 0]).astype(np.uint8)
            guard_distance = cv2.distanceTransform(1-guard, cv2.DIST_L2, 5)
            outer &= dense == 0
            candidates = (ridges & outer.astype(np.uint8))
            candidate_width = cv2.distanceTransform(candidates, cv2.DIST_L2, 5)
            count, line_labels, line_stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
            kept = np.zeros_like(candidates)
            for label in range(1, count):
                sx, sy, sw, sh, area = line_stats[label]
                span = max(sw, sh)
                if span < max(6, fw*.018) or area < max(5, fw*.012):
                    continue
                component = line_labels[sy:sy+sh, sx:sx+sw] == label
                # Broad colored patches may join a true strand. They cannot
                # be reconstructed as thin flyaways without damaging scenery.
                local_width = candidate_width[sy:sy+sh, sx:sx+sw][component]
                if np.quantile(local_width, .95) > max(2.3, strand_width*.55):
                    continue
                distances = guard_distance[sy:sy+sh, sx:sx+sw][component]
                # Attachments can be interrupted by antialiasing or the small
                # core guard. A remote background line is never enough.
                if distances.min() > max(5, fw*.032):
                    continue
                yy, xx = np.nonzero(component)
                covariance = np.cov(np.stack((xx, yy)).astype(np.float32))
                eigenvalues = np.linalg.eigvalsh(covariance)
                slender = eigenvalues[-1] / max(.25, eigenvalues[0]) >= 2.5
                network = span >= max(15, fw*.055) and area / max(1, sw*sh) < .68
                if not (slender or network):
                    continue
                kept[sy:sy+sh, sx:sx+sw][component] = 1
            if not np.any(kept):
                continue
            expansion = max(1, round(strand_width*.3))
            kept = cv2.dilate(kept, _ellipse(expansion))
            kept[~outer] = 0
            selected[y0:y1, x0:x1] |= kept
        selected[protected_faces != 0] = 0
        if skin is not None:
            selected[skin > .05] = 0
        if scale < 1:
            selected = cv2.resize(selected, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        if original_skin is not None:
            selected[original_skin > .05] = 0
        return selected.astype(np.float32)


def cleanup_auto_hair(rgb: np.ndarray, removal_mask: np.ndarray,
                      strength: float = 100) -> np.ndarray:
    """Inpaint selected outer strands and blend with a 0..100 strength.

    Zero is exact identity. Every zero-mask pixel remains byte-for-byte equal
    to the input at every strength; source arrays are never modified.
    """
    source = _image(rgb)
    mask = _mask(removal_mask, source.shape[:2], "Automatic hair removal mask")
    strength = float(strength)
    if not math.isfinite(strength) or not 0 <= strength <= 100:
        raise ValueError("Automatic hair strength must be within 0..100")
    result = source.copy()
    binary = (mask > .001).astype(np.uint8)
    if strength == 0 or not np.any(binary) or np.all(binary):
        return result
    yy, xx = np.nonzero(binary)
    scale = max(source.shape[:2]) / 1400.0
    radius = max(2, min(12, 3.0*scale))
    padding = max(12, math.ceil(radius*4))
    x0, x1 = max(0, int(xx.min())-padding), min(source.shape[1], int(xx.max())+padding+1)
    y0, y1 = max(0, int(yy.min())-padding), min(source.shape[0], int(yy.max())+padding+1)
    crop = source[y0:y1, x0:x1]
    local = binary[y0:y1, x0:x1]
    repaired = cv2.inpaint(crop, local*255, radius, cv2.INPAINT_TELEA)
    alpha = mask[y0:y1, x0:x1] * (strength/100)
    blended = np.rint(crop.astype(np.float32) +
                      (repaired.astype(np.float32)-crop)*alpha[..., None])
    result[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return result
