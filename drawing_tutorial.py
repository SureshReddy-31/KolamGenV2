"""Approximate progressive drawing guide for generated Kolam images.

The current generator returns rasterized reference-derived images, not an ordered
artist stroke list. These frames reveal existing linework from centre to edge;
they do not claim to recover the true sequence in which the design was drawn.
"""

import cv2
import numpy as np

STEPS = 5

FAMILY_GUIDANCE = {
    "Padi": (
        "Locate the central square and the main symmetry axes. Lightly mark the design's outer limits.",
        "Begin with the central square or diamond and the innermost lines visible in the guide.",
        "Extend the layered straight lines and corner connections outward.",
        "Continue matching the repeated borders and decorative curves on all sides.",
        "Complete the outer details and compare the finished drawing with the generated Kolam.",
    ),
    "Pulli": (
        "Study the reference: identify visible dots and their approximate arrangement before drawing.",
        "Mark the central dots and trace the innermost visible connections around them.",
        "Continue the middle loops, maintaining space around the visible dots.",
        "Repeat the surrounding curves and match their spacing and symmetry.",
        "Finish the remaining loops and dots; compare the result with the complete reference.",
    ),
    "Sikku": (
        "Observe the dot layout and note where curves pass around dots instead of through them.",
        "Begin tracing the centre of the weave, following the guide carefully at intersections.",
        "Extend the continuous-looking curves toward the middle region.",
        "Trace the outer loops; check crossings against the reference rather than guessing connections.",
        "Complete the perimeter and compare every crossing and loop with the final image.",
    ),
    "Lotus": (
        "Locate the lotus centre and estimate its main vertical or radial symmetry.",
        "Sketch the central petals and inner outlines shown in the guide.",
        "Add the surrounding petals in matching sizes and directions.",
        "Build outward with leaves, curls and small decorative details visible in the image.",
        "Finish the outer petals and decorations; compare their placement with the final Kolam.",
    ),
}

DEFAULT_GUIDANCE = (
    "Study the overall design, centre and repeated motifs before starting.",
    "Trace the innermost curves or shapes highlighted in the guide.",
    "Extend the pattern outward, repeating matching motifs where visible.",
    "Continue the remaining surrounding curves and decorations.",
    "Complete the design and compare it with the original generated image.",
)


def _foreground_mask(img):
    """Identify bright/coloured artwork with robust background contrast.

    No dot or stroke-order inference is claimed. This is purely a visual reveal.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected an OpenCV BGR image")
    height, width = img.shape[:2]
    if min(height, width) < 32:
        raise ValueError("Image is too small for a drawing tutorial")
    border = np.concatenate((img[0, :, :], img[-1, :, :], img[:, 0, :], img[:, -1, :]), axis=0)
    bg = np.median(border, axis=0).astype(np.float32)
    rgbdiff = np.max(np.abs(img.astype(np.float32) - bg[None, None, :]), axis=2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bggray = float(np.mean(bg))
    # Distinguish high-contrast drawing pixels from background texture.
    mask = (rgbdiff > 50) & (np.abs(gray.astype(np.float32) - bggray) > 35)
    # The principal background is dark for supported outputs; retain bright curves.
    if bggray < 130:
        mask |= gray > max(145, bggray + 85)
    mask = mask.astype(np.uint8)
    count = int(mask.sum())
    if count < 50:
        # Fall back to high contrast with the border, avoiding a blank walkthrough.
        mask = np.uint8(rgbdiff > 30)
    return mask.astype(bool), bg.astype(np.uint8)


def build_tutorial(image, kolam_type):
    """Return five cumulative visual frames and specific explanatory text.

    Frames 1–4 reveal pixels in concentric regions, using a faint complete
    reference for alignment. Frame 5 preserves the exact generated output.
    """
    image = np.asarray(image)
    fg, bg = _foreground_mask(image)
    h, w = fg.shape
    y, x = np.mgrid[:h, :w]
    # Artwork centroid from the foreground bounding box, not surrounding margins.
    ys, xs = np.where(fg)
    if len(xs):
        cx = (float(xs.min()) + float(xs.max())) / 2
        cy = (float(ys.min()) + float(ys.max())) / 2
    else:
        cx, cy = (w - 1) / 2, (h - 1) / 2
    dist = np.sqrt(((x - cx) / max(w, 1)) ** 2 + ((y - cy) / max(h, 1)) ** 2)
    values = dist[fg]
    bounds = np.quantile(values, [0.25, 0.50, 0.75]) if len(values) else np.array([.10, .20, .30])

    # Same generated artwork is always faintly visible for orientation. The bold
    # progressively revealed strokes are never painted or synthesized as new lines.
    backdrop = np.empty_like(image)
    backdrop[...] = bg
    faint = cv2.addWeighted(backdrop, 0.84, image, 0.16, 0)
    frames = [faint]
    for boundary in bounds:
        revealed = fg & (dist <= float(boundary))
        frame = faint.copy()
        frame[revealed] = image[revealed]
        frames.append(frame)
    frames.append(image.copy())

    # Steps 0–4 correspond to initial guide + 3 reveals + final output.
    assert len(frames) == STEPS
    guidance = FAMILY_GUIDANCE.get(kolam_type, DEFAULT_GUIDANCE)
    return {"frames": frames, "instructions": guidance,
            "notice": "Approximate visual drawing guide: the original artist's stroke order and exact dot coordinates are not known."}
