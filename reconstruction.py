"""
Kolam reconstruction (OpenCV + NumPy only, no machine learning).

Input : the analysis of an uploaded image (see analyze() in app.py), which holds the
        cleaned black/white pattern, the detected dots, contours and the skeleton.
Output: a clean BLACK-AND-WHITE redrawing (black lines on white) plus honest checks.

Two ways of redrawing:
  outline      - fill the simplified contours of the strokes (keeps stroke thickness)
  centre-line  - redraw the 1-pixel skeleton as strokes of one average width

The result is ALWAYS an approximation. It is redrawn from a thresholded image, so it can
never contain more than that image kept. To avoid over-claiming, the module measures the
redrawn picture with the same counters used on the original and reports both sets of
numbers, together with a list of limitations. It never says "perfect" or "exact".

The input analysis is only read, never changed.
"""

import cv2
import numpy as np

from feature_extraction import SMALL_HOLE_AREA, find_contours, split_dots_and_strokes

SCALE = 2             # the redrawn image is made at 2x size for smooth edges
FRACTION_BITS = 2     # OpenCV drawing in 1/4-pixel steps (needed to line up pixel centres at 2x)
DEFAULT_TOLERANCE = 0.25  # outline smoothing; higher values look smoother but can close narrow gaps
TOLERANCE_PX = 2      # pixel comparisons forgive shifts of up to this many pixels
CLOSE_LEVEL = 0.90    # "close" needs at least this much covered / correct ink


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def _fixed(points, scale):
    """Pixel (x, y) of the working image -> the CENTRE of its block in the scaled canvas.

    Pixel x covers canvas pixels scale*x ... scale*x+scale-1, whose centre is
    scale*x + (scale-1)/2. Plain `x * scale` would shift the whole drawing by a
    fraction of a pixel. Values are returned in 1/4-pixel units (FRACTION_BITS).
    """
    return (points.astype(np.int32) * (scale << FRACTION_BITS) + 2 * (scale - 1)).reshape(-1, 1, 2)


def _draw_dots(canvas, dots, scale):
    q = 1 << FRACTION_BITS
    for x, y, r in dots:
        centre = (int(round((scale * x + (scale - 1) / 2) * q)), int(round((scale * y + (scale - 1) / 2) * q)))
        cv2.circle(canvas, centre, max(2 * q, int(round(r * scale * q))), 255, -1, cv2.LINE_AA, shift=FRACTION_BITS)


def _draw_outline(analysis, eps, scale):
    """Contour method. Every stroke contour is simplified with approxPolyDP (tolerance
    `eps` pixels) and filled; holes are painted back to white; dots become circles.

    A contour runs through the centres of the outermost ink pixels, so filling it
    covers only half of those pixels. Drawing the contour itself as a thin ring
    puts them back, which keeps strokes at their true thickness. Tiny speckle holes
    (noise) are skipped, so they are filled in."""
    h, w = analysis["clean"].shape
    canvas = np.zeros((h * scale, w * scale), np.uint8)  # 0 = background, 255 = ink
    contours, depths = analysis["contours"], analysis["depths"]
    drawn = []
    for i in sorted(range(len(contours)), key=lambda i: depths[i]):  # outer shapes first
        is_ink = depths[i] % 2 == 0
        if not is_ink and cv2.contourArea(contours[i]) < SMALL_HOLE_AREA:
            continue
        c = cv2.approxPolyDP(contours[i], eps, True) if eps > 0 else contours[i]
        drawn.append(c)
        if len(c) >= 3:
            cv2.fillPoly(canvas, [_fixed(c, scale)], 255 if is_ink else 0, lineType=cv2.LINE_AA, shift=FRACTION_BITS)
    for c in drawn:  # the contour pixels themselves are ink
        cv2.polylines(canvas, [_fixed(c, scale)], len(c) >= 3, 255, 1, cv2.LINE_AA, shift=FRACTION_BITS)
    _draw_dots(canvas, analysis["dots"], scale)
    return canvas


def _draw_centreline(analysis, scale):
    """Skeleton method. The 1-pixel skeleton is thickened to the average stroke width,
    which gives uniform, round-ended strokes. Returns (canvas, width) or (None, reason)."""
    skeleton = analysis.get("skeleton")
    if skeleton is None:
        return None, "the skeleton could not be computed for this image"
    length = int(skeleton.sum())
    if length == 0:
        return None, "the skeleton is empty (no lines or curves, only dots)"
    h, w = skeleton.shape
    # Stroke width = twice the typical distance from the centre-line to the stroke edge.
    # (Area / length overshoots on short dashes, because the skeleton stops short of the ends.)
    distance = cv2.distanceTransform((analysis["strokes"] > 0).astype(np.uint8), cv2.DIST_L2, 5)
    width = 2.0 * float(np.median(distance[skeleton]))
    diameter = max(3, int(round(width)))
    thick = cv2.dilate(skeleton.astype(np.uint8) * 255,
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))
    big = cv2.resize(thick, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
    big = cv2.GaussianBlur(big, (0, 0), 0.6 * scale)  # smooths the pixel stair-steps
    canvas = ((big > 127) * 255).astype(np.uint8)
    _draw_dots(canvas, analysis["dots"], scale)
    return canvas, width


# ----------------------------------------------------------------------
# Measuring the redrawn picture (the honest part)
# ----------------------------------------------------------------------
def _structure(mask, p):
    """Count dots, stroke pieces and holes with the same counters used on the original."""
    _, strokes, dots, _, pieces = split_dots_and_strokes(
        mask.astype(np.uint8) * 255, p["min_area"], p["max_dot_area"])
    holes = 0
    if cv2.countNonZero(strokes):
        contours, depths, _ = find_contours(strokes)
        holes = sum(1 for c, d in zip(contours, depths)
                    if d % 2 == 1 and cv2.contourArea(c) >= SMALL_HOLE_AREA)
    return {"dots": len(dots), "pieces": len(pieces), "holes": holes}


def _near(mask, tol=TOLERANCE_PX):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _evaluate(canvas, processed, processed_counts, p):
    """Turn a drawn canvas into a candidate result with measurements."""
    h, w = processed.shape
    small = canvas if canvas.shape == (h, w) else cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    mask = small > 127
    counts = _structure(mask, p)
    union = np.logical_or(mask, processed).sum()
    covered = float((processed & _near(mask)).sum() / processed.sum()) if processed.sum() else None
    correct = float((mask & _near(processed)).sum() / mask.sum()) if mask.sum() else None
    same = {k: counts[k] == processed_counts[k] for k in counts}
    return {
        "canvas": canvas, "mask": mask, "counts": counts, "same": same,
        "iou": float(np.logical_and(mask, processed).sum() / union) if union else None,
        "covered": covered, "correct": correct,
        "close": bool(all(same.values()) and covered is not None and correct is not None
                      and covered >= CLOSE_LEVEL and correct >= CLOSE_LEVEL),
    }


def _pct(v):
    return "not available" if v is None else f"{v * 100:.0f}%"


# ----------------------------------------------------------------------
# Public function
# ----------------------------------------------------------------------
def _draw_faithful(analysis, scale):
    """High-resolution faithful trace of retained foreground pixels.

    Keeps fine components and holes intact at working-image resolution instead
    of simplifying them into contours or average-width skeleton strokes.
    """
    mask=np.asarray(analysis["clean"],np.uint8)
    return cv2.resize(mask,(mask.shape[1]*scale,mask.shape[0]*scale),interpolation=cv2.INTER_NEAREST)


def _draw_clean(analysis, scale):
    """Gentle cosmetic smoothing without contour simplification or loop rewiring.

    This only anti-aliases the retained mask at export resolution. It does not
    claim to reconstruct pixels that were missing in the upload.
    """
    mask = np.asarray(analysis["clean"], np.uint8)
    h, w = mask.shape
    big = cv2.resize(mask, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
    return big


def reconstruct_kolam(analysis, p, method="auto", tolerance=DEFAULT_TOLERANCE):
    """Redraw the Kolam as a clean black-and-white image and check how close it is.

    analysis : dict from analyze() in app.py (only read)
    p        : the processing settings (needs min_area and max_dot_area)
    method   : "auto", "outline" or "centreline"
    tolerance: outline smoothing in pixels (approxPolyDP tolerance, 0 = none). Higher
               values look smoother but can close narrow gaps between strokes.

    Returns a dict:
      image        black lines on white, uint8, SCALE times the working size
      mask         redrawn ink at working size (bool)
      method_used / method_requested / why
      checks       rows for a table (counts and overlap, processed vs redrawn)
      verdict      "close" or "partial";  summary: one honest sentence or two
      limitations  list of plain-language limits that apply to THIS result
    """
    processed = analysis["clean"] > 0
    processed_counts = _structure(processed, p)

    # V10: evaluate only the redraw method that is actually needed.
    # In V9, all four candidates (including expensive distance transforms and
    # connected-component checks) were calculated even for Faithful Trace.
    why = ""
    width = None
    if method == "faithful":
        used, why = "faithful", "pixel-faithful tracing preserves the extracted ink without contour simplification"
        chosen = _evaluate(_draw_faithful(analysis, SCALE), processed, processed_counts, p)
    elif method == "clean":
        used, why = "clean", "gentle anti-aliased export of the detected ink; no contour simplification"
        chosen = _evaluate(_draw_clean(analysis, SCALE), processed, processed_counts, p)
    elif method == "outline":
        used, why = "outline", "you chose the outline method"
        chosen = _evaluate(_draw_outline(analysis, tolerance, SCALE), processed, processed_counts, p)
    else:
        # In Auto mode, skeleton confidence is checked before doing any of
        # the expensive centreline reconstruction work.
        status = analysis.get("skeleton_status")
        need_centre = method == "centreline" or status in ("passed", "partly passed")
        centre = None
        centre_problem = "the skeleton did not pass its consistency checks"
        if need_centre:
            canvas, info = _draw_centreline(analysis, SCALE)
            if canvas is not None:
                width = info
                centre = _evaluate(canvas, processed, processed_counts, p)
            else:
                centre_problem = info
        if method == "centreline" and centre is not None:
            used, chosen, why = "centreline", centre, "you chose the centre-line method"
        elif method == "auto" and centre is not None and centre["close"]:
            used, chosen = "centreline", centre
            why = "the skeleton passed its checks and the centre-line redraw matches the processed image's dot, piece and hole counts"
        else:
            used = "outline"
            chosen = _evaluate(_draw_outline(analysis, tolerance, SCALE), processed, processed_counts, p)
            if method == "centreline":
                why = f"the centre-line method is not possible here ({centre_problem}), so the outline method was used"
            elif centre is not None:
                why = "the centre-line redraw did not match the processed image well enough"
            else:
                why = f"the centre-line method is not possible or trusted ({centre_problem})"

    # ---- checks table ---------------------------------------------------------
    rows = []
    for key, label in (("dots", "Dots"), ("pieces", "Connected stroke pieces"), ("holes", "Enclosed regions (holes)")):
        rows.append({"check": label, "processed": processed_counts[key], "redrawn": chosen["counts"][key],
                     "result": "same" if chosen["same"][key] else "different"})
    rows.append({"check": f"Processed ink covered by the redrawing (within {TOLERANCE_PX} px)", "processed": "-",
                 "redrawn": _pct(chosen["covered"]), "result": "measured"})
    rows.append({"check": f"Redrawn ink that is also in the processed image (within {TOLERANCE_PX} px)", "processed": "-",
                 "redrawn": _pct(chosen["correct"]), "result": "measured"})
    rows.append({"check": "Strict pixel overlap (IoU)", "processed": "-",
                 "redrawn": "not available" if chosen["iou"] is None else f"{chosen['iou']:.2f}", "result": "measured"})

    # ---- honest wording -------------------------------------------------------
    diffs = [f"{label}: processed {processed_counts[k]}, redrawn {chosen['counts'][k]}"
             for k, label in (("dots", "dots"), ("pieces", "stroke pieces"), ("holes", "holes"))
             if not chosen["same"][k]]
    high_overlap = (chosen["covered"] is not None and chosen["correct"] is not None
                    and chosen["covered"] >= CLOSE_LEVEL and chosen["correct"] >= CLOSE_LEVEL)
    if chosen["close"]:
        summary = ("Close approximation. The redrawing has the same number of dots, stroke pieces and holes as "
                   f"the processed image and covers {_pct(chosen['covered'])} of its ink. It is still a redrawing, "
                   "not a copy, so fine details can differ.")
    elif high_overlap:
        summary = ("Partial approximation. The redrawing overlaps the processed image closely (it covers "
                   f"{_pct(chosen['covered'])} of its ink, and {_pct(chosen['correct'])} of the redrawn ink is in the "
                   "processed image), but some counts differ (" + "; ".join(diffs) + "), so some features were merged, "
                   "split or lost. Compare the counts in the table, and switch on the difference view to see where.")
    else:
        bits = diffs + ([f"covers only {_pct(chosen['covered'])} of the processed ink"]
                        if chosen["covered"] is not None and chosen["covered"] < CLOSE_LEVEL else []) + \
                       ([f"only {_pct(chosen['correct'])} of the redrawn ink matches the processed image"]
                        if chosen["correct"] is not None and chosen["correct"] < CLOSE_LEVEL else [])
        summary = ("Partial approximation. The redrawing differs from the processed image (" +
                   "; ".join(bits) + "). Treat it as a rough sketch.")

    limits = ["It is redrawn from the thresholded image, so anything the thresholding lost (faint lines, parts hidden "
              "by shadows or glare) cannot be recovered.",
              "Dots are recovered only if they were found as separate round blobs. A dot touching a line is part of "
              "the line and is not drawn separately, and it cannot be known how many such dots were missed.",
              "The reconstruction does not decide whether the original was drawn as one continuous line, and it does "
              "not judge whether the pattern follows traditional Kolam rules."]
    if used == "faithful":
        limits.insert(0,"The faithful trace preserves the thresholded mask, including any noise that survived preprocessing. It is not a recovered ground-truth Kolam.")
    elif used == "centreline":
        limits.insert(0, f"All strokes are redrawn with one average width ({width:.1f} px) and rounded ends. Thickness "
                         "changes, and short side-branches the skeleton step ignored, are lost.")
    else:
        limits.insert(0, f"Outlines are simplified (tolerance {tolerance:g} px), so small wiggles are smoothed away. "
                         "Stroke thickness is kept as it was, including uneven edges from the thresholding.")
    if not analysis["dots"]:
        limits.append("No dots were detected, so none are drawn.")
    if diffs:
        limits.insert(0, "Counts differ from the processed image (" + "; ".join(diffs) + "). "
                         "Some structure was merged, split or lost.")

    return {"image": np.where(chosen["canvas"] > 127, 0, 255).astype(np.uint8), "mask": chosen["mask"],
            "method_used": used, "method_requested": method, "why": why, "checks": rows,
            "verdict": "close" if chosen["close"] else "partial", "summary": summary, "limitations": limits,
            "stroke_width": width, "tolerance": tolerance}
