"""Native-resolution background continuation for narrow exterior hair holes.

Only observed background is a donor. Foreground context, other strands and the
complete removal support are excluded even if they will not be written here.
This is local image reconstruction, not an additional trained model.
"""
from __future__ import annotations

import numpy as np
import cv2


def _match_texture(rgb, selected_y, selected_x, known):
    """Find locally matching observed patches for repeated/crossing texture.

    Fit only to visible pixels around the hole; a donor center must also be
    observed. No match with a sufficiently low residual means no permission
    to claim a correct texture. This is an exemplar search, not PatchMatch's
    randomized propagation algorithm or a trained model.
    """
    height, width = known.shape
    count = len(selected_y)
    result = np.zeros((count, 3), np.float32)
    accepted = np.zeros(count, bool)
    py, px = np.meshgrid(np.arange(-15, 16, 3), np.arange(-15, 16, 3), indexing='ij')
    py, px = py.ravel(), px.ravel()
    offsets = [(s*dx, s*dy) for s in range(2, 41, 2)
               for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1))]
    for start in range(0, count, 768):
        stop = min(count, start+768)
        cy, cx = selected_y[start:stop], selected_x[start:stop]
        ty, tx = cy[:, None]+py, cx[:, None]+px
        inside = (ty>=0)&(ty<height)&(tx>=0)&(tx<width)
        ty, tx = np.clip(ty,0,height-1), np.clip(tx,0,width-1)
        target_known = inside & known[ty,tx]
        indices = np.arange(start,stop)
        eligible = target_known.sum(axis=1) >= 40
        if not np.any(eligible):
            continue
        indices=indices[eligible];cy,cx=cy[eligible],cx[eligible]
        ty,tx,target_known=ty[eligible],tx[eligible],target_known[eligible]
        target = rgb[ty,tx].astype(np.float32)
        best = np.full(len(cy), np.inf, np.float32)
        best_dx = np.zeros(len(cy), np.int32); best_dy = best_dx.copy()
        values = np.zeros((len(cy),3), np.float32)
        def consider(dx, dy):
            dy, dx = np.broadcast_to(dy,cy.shape), np.broadcast_to(dx,cx.shape)
            sy, sx = cy+dy, cx+dx
            center_valid = (sy>=0)&(sy<height)&(sx>=0)&(sx<width)
            sy, sx = np.clip(sy,0,height-1), np.clip(sx,0,width-1)
            center_valid &= known[sy,sx]
            if not np.any(center_valid):return
            qy, qx = ty+dy[:,None], tx+dx[:,None]
            valid = (qy>=0)&(qy<height)&(qx>=0)&(qx<width)
            qy, qx = np.clip(qy,0,height-1), np.clip(qx,0,width-1)
            valid &= target_known & known[qy,qx]
            samples = valid.sum(axis=1)
            difference = rgb[qy,qx].astype(np.float32)-target
            residual = np.sum(np.mean(difference*difference,axis=2)*valid,axis=1)/np.maximum(samples,1)
            improve = center_valid & (samples>=40) & (residual<best)
            best[improve] = residual[improve]
            best_dx[improve], best_dy[improve] = dx[improve], dy[improve]
            values[improve] = rgb[sy[improve],sx[improve]]
        for dx,dy in offsets:consider(dx,dy)
        # Refine phase around the best coarse displacement at pixel precision.
        dx0,dy0=best_dx.copy(),best_dy.copy()
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                if dx or dy:consider(dx0+dx,dy0+dy)
        trusted = best <= 9  # <=3 RGB levels RMS on >=40 observed samples.
        result[indices] = values
        accepted[indices] = trusted
    return result, accepted


def continue_background(rgb, selection, context, radius=32):
    """Return sparse reconstructed colors and confidence at selected pixels.

    Opposing clean samples continue a wall/wood contour along its least
    changing direction. No averaging across the whole hidden person, image
    resizing, or generated pixels used as donors. Unsupported wide gaps are
    left to the neural backend. Work is restricted to the selection and its
    local donor neighborhood, including on large export images.
    """
    height, width = selection.shape
    yy, xx = np.nonzero(selection)
    count = len(yy)
    colors = np.zeros((count, 3), np.float32)
    confidence = np.zeros(count, np.float32)
    if not count:
        return colors, confidence
    margin = max(196, int(radius)+4)
    x0, x1 = max(0, int(xx.min())-margin), min(width, int(xx.max())+margin+1)
    y0, y1 = max(0, int(yy.min())-margin), min(height, int(yy.max())+margin+1)
    if (x0, y0, x1, y1) != (0, 0, width, height):
        # Translation preserves np.nonzero's row-major order used by callers.
        return continue_background(rgb[y0:y1, x0:x1], selection[y0:y1, x0:x1],
                                   context[y0:y1, x0:x1], radius)
    known = (context == 0) & ~selection.astype(bool)
    # A donor needs a fully observed small neighborhood. Otherwise a missed
    # one-pixel hair or a sample immediately against foreground can be copied
    # into many repaired pixels. Reject isolated photographic outliers while
    # keeping normal grain and straight scene edges unchanged.
    safe_donor = cv2.erode(known.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    median = cv2.medianBlur(rgb, 5)
    deviation = np.mean(np.abs(rgb.astype(np.float32)-median.astype(np.float32)), axis=2)
    donor_rgb = np.where((deviation > 12)[..., None], median, rgb)
    score = np.full(count, np.inf, np.float32)
    for vx, vy in ((1, 0), (0, 1), (1, 1), (-1, 1),
                   (2, 1), (1, 2), (-1, 2), (-2, 1)):
        endpoints = []
        unit = float(np.hypot(vx, vy))
        for sign in (-1, 1):
            distance = np.zeros(count, np.float32)
            values = np.zeros((count, 3), np.float32)
            todo = np.arange(count)
            for step in range(1, max(2, int(radius / unit)) + 1):
                if not len(todo):
                    break
                sy, sx = yy[todo] + vy*step*sign, xx[todo] + vx*step*sign
                inside = (sy >= 0) & (sy < height) & (sx >= 0) & (sx < width)
                sy, sx = np.clip(sy, 0, height-1), np.clip(sx, 0, width-1)
                found = inside & known[sy, sx]
                index = todo[found]
                distance[index] = step*unit
                values[index] = rgb[sy[found], sx[found]]
                todo = todo[~found]
            endpoints.append((distance, values))
        (d1, c1), (d2, c2) = endpoints
        span = np.maximum(d1+d2, 1)
        # Repeated texture/contours should continue along matching colors,
        # rather than mix the two sides of an architectural edge.
        difference = np.mean(np.abs(c1-c2), axis=1)
        cost = difference + span*.65 + np.abs(d1-d2)*.25
        supported = (d1 > 0) & (d2 > 0) & (span <= 48)
        update = supported & (cost < score)
        estimate = (c1*d2[:, None] + c2*d1[:, None]) / span[:, None]
        colors[update] = estimate[update]
        score[update] = cost[update]
        # Narrow gaps are handled locally; only wider uncertain gaps fade
        # toward LaMa. This also avoids loading a model for a simple thin line.
        confidence[update] = np.clip((48-span[update])/16, 0, 1)
    # A conservative alpha matte often excludes a wide halo of perfectly
    # visible background around hair. Opposing rays cannot cross that halo.
    # Project the nearest *observed background* instead of asking LaMa to
    # invent a person-sized hole. Keep the donor's color/texture rather than
    # blend unrelated colors across a corner. Very distant donors remain a
    # neural/smooth-field fallback.
    unresolved = confidence < 1
    if np.any(safe_donor):
        distance, labels = cv2.distanceTransformWithLabels(
            (~safe_donor).astype(np.uint8), cv2.DIST_L2, 5,
            labelType=cv2.DIST_LABEL_PIXEL)
        ky, kx = np.nonzero(safe_donor)
        lookup = np.zeros((len(ky)+1, 3), np.float32)
        lookup[labels[ky, kx]] = donor_rgb[ky, kx]
        d = distance[yy, xx]
        projected = lookup[labels[yy, xx]]
        weight = np.clip((192-d)/64, 0, 1)
        use = unresolved & (weight > confidence)
        colors[use], confidence[use] = projected[use], weight[use]
        # A flat wall, a single scene edge and repeated grain need different
        # treatment. The gradient tensor distinguishes a coherent contour
        # (wood/straight edge) from high-energy crossing texture. Continuing
        # one color across a checker/crosshatch loses its phase; let the model
        # reconstruct those ambiguous patches instead. Statistics use only
        # fully observed donors, never the person/unknown context.
        pixels = rgb.astype(np.float32)
        gx = cv2.Sobel(pixels, cv2.CV_32F, 1, 0, ksize=3)/8
        gy = cv2.Sobel(pixels, cv2.CV_32F, 0, 1, ksize=3)/8
        observed = safe_donor.astype(np.float32)
        mass = cv2.boxFilter(observed, -1, (17, 17))
        def moment(value):
            return cv2.boxFilter(value*observed, -1, (17, 17))/np.maximum(mass, 1e-6)
        jxx = moment(np.mean(gx*gx, axis=2))
        jyy = moment(np.mean(gy*gy, axis=2))
        jxy = moment(np.mean(gx*gy, axis=2))
        energy = jxx+jyy
        coherence = np.sqrt((jxx-jyy)**2+4*jxy*jxy)/np.maximum(energy, 1e-6)
        complexity = np.clip((energy-2)/4, 0, 1)*np.clip((.7-coherence)/.35, 0, 1)
        texture_lookup = np.zeros(len(ky)+1, np.float32)
        texture_lookup[labels[ky, kx]] = complexity[ky, kx]
        ambiguity = texture_lookup[labels[yy, xx]]
        # A distant donor's crossing grain does not prove that the hidden
        # pixel lies on that texture. Require nearby observed support before
        # replacing local continuation with a texture/model reconstruction;
        # otherwise this recreates the large-halo generative speckle problem.
        nearby = cv2.boxFilter(observed,-1,(31,31))[yy,xx]
        ambiguity[nearby < 1/3] = 0
        confidence *= 1-ambiguity
        textured = ambiguity > .2
        if np.any(textured):
            matched, trusted = _match_texture(rgb, yy[textured], xx[textured], safe_donor)
            indices = np.flatnonzero(textured)[trusted]
            colors[indices], confidence[indices] = matched[trusted], 1
    return colors, confidence
