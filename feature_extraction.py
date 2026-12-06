"""
Kolam feature extraction (OpenCV + NumPy only, no machine learning).

Input : a binary image where the Kolam pattern is white (from preprocessing).
Output: a dictionary (see extract_features) holding
  - the real detections (dots, contours, skeleton, end/junction points),
  - `features`: the 12 numbers used by the Random Forest tab (unchanged),
  - `rows`: a list of measurements where every value is labelled as
        Detected | Measured | Estimated | Not available.

Honesty rule: if something cannot be found or cannot be checked reliably, its
value is None and the note explains why. Nothing is guessed or replaced by a
default number.
"""

import cv2
import numpy as np

# ----------------------------------------------------------------------
# Labels used in the feature table
# ----------------------------------------------------------------------
DETECTED = "Detected"          # objects actually found in the image and counted
MEASURED = "Measured"          # a number calculated directly from pixels or detected objects
ESTIMATED = "Estimated"        # an approximation or heuristic: a guide, not a fact
UNAVAILABLE = "Not available"  # could not be found or checked reliably: no value shown

GROUPS = ["Dots", "Shapes and connectivity", "Symmetry", "Skeleton (line structure)"]

MAX_THINNING_STEPS = 40      # strokes thicker than ~80 px are not thinned
MAX_DOTS_FOR_SPACING = 1500  # more "dots" than this is almost certainly noise
SMALL_HOLE_AREA = 30         # holes smaller than this (px^2) are speckle noise, not loops
PRUNE_WIDTHS = 1.5           # skeleton side-branches shorter than this many stroke widths are ignored


# ----------------------------------------------------------------------
# 1. Dots, noise and stroke pieces
# ----------------------------------------------------------------------
def split_dots_and_strokes(binary, min_area, max_dot_area):
    """Label connected white blobs and sort them into noise, dots and stroke pieces.

    A dot is a small, roundish blob that is not joined to any line.
    Returns (clean, strokes, dots, noise_count, piece_areas):
      clean       - pattern without noise (dots + strokes)
      strokes     - lines/curves only
      dots        - list of (x, y, radius)
      piece_areas - pixel area of every connected stroke piece
    """
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    is_dot = np.zeros(n, dtype=bool)
    dots = []
    noise_count = 0
    for i in range(1, n):  # label 0 is the background
        w, h, area = int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
        if area < min_area:
            noise_count += 1  # too small: treat as noise
            continue
        keep[i] = True
        roundish = 0.6 <= w / h <= 1.67 and area / (w * h) >= 0.55
        if area <= max_dot_area and roundish:
            is_dot[i] = True
            dots.append((float(centroids[i][0]), float(centroids[i][1]), float(np.sqrt(area / np.pi))))
    clean = (keep[labels] * 255).astype(np.uint8)
    strokes = ((keep & ~is_dot)[labels] * 255).astype(np.uint8)
    piece_areas = [int(stats[i, 4]) for i in range(1, n) if keep[i] and not is_dot[i]]
    return clean, strokes, dots, noise_count, piece_areas


def dot_spacing(dots):
    """Median nearest-neighbour distance between dots and its variation (%).

    Returns None when there are too few dots (or so many that they must be noise).
    """
    if len(dots) < 4 or len(dots) > MAX_DOTS_FOR_SPACING:
        return None
    pts = np.array([(x, y) for x, y, _ in dots])
    dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(axis=1)
    median = float(np.median(nearest))
    return median, float(nearest.std() / median * 100) if median > 0 else None


# ----------------------------------------------------------------------
# 2. Contours and curve-like shapes
# ----------------------------------------------------------------------
def find_contours(strokes):
    """Return (contours, depths, curved).

    depths: 0 = outer edge, 1 = hole, 2 = island inside a hole, ...
    curved: heuristic - an outline that needs many polygon corners is "curve-like".
    """
    contours, hierarchy = cv2.findContours(strokes, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours)
    depths = []
    for i in range(len(contours)):
        d, parent = 0, hierarchy[0][i][3]
        while parent != -1:
            d += 1
            parent = hierarchy[0][parent][3]
        depths.append(d)
    curved = []
    for c in contours:
        perimeter = cv2.arcLength(c, True)
        if perimeter < 20:
            curved.append(False)
            continue
        approx = cv2.approxPolyDP(c, 0.015 * perimeter, True)
        curved.append(len(approx) >= 8)
    return contours, depths, curved


# ----------------------------------------------------------------------
# 3. Symmetry
# ----------------------------------------------------------------------
def symmetry_scores(clean):
    """Compare the pattern with its flipped/rotated copies.

    Method: crop to the pattern, pad to a centred square, shrink to 128x128,
    thicken lines slightly (tolerance for small shifts), then measure the
    overlap (IoU = intersection / union). 1.0 = identical, 0.0 = no overlap.
    """
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(clean))
    crop = clean[y:y + h, x:x + w]
    side = max(w, h)
    square = np.zeros((side, side), np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    square[oy:oy + h, ox:ox + w] = crop
    square = cv2.resize(square, (128, 128), interpolation=cv2.INTER_AREA)
    a = cv2.dilate((square > 64).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def iou(b):
        union = np.logical_or(a, b).sum()
        return float(np.logical_and(a, b).sum() / union) if union else 0.0

    return {
        "bbox_aspect": w / h,
        "sym_left_right": iou(a[:, ::-1]),
        "sym_up_down": iou(a[::-1, :]),
        "sym_rot180": iou(a[::-1, ::-1]),
        "sym_rot90": iou(np.rot90(a)),
        "sym_diagonal": iou(a.T),
    }


# ----------------------------------------------------------------------
# 4. Skeleton (thin centre-lines), end points and intersections
# ----------------------------------------------------------------------
def _neighbours(mask):
    """The 8 neighbours of every pixel (clockwise, starting at North), as 0/1 arrays."""
    m = np.pad(mask.astype(np.uint8), 1)
    h, w = mask.shape
    return [m[0:h, 1:w + 1], m[0:h, 2:w + 2], m[1:h + 1, 2:w + 2], m[2:h + 2, 2:w + 2],
            m[2:h + 2, 1:w + 1], m[2:h + 2, 0:w], m[1:h + 1, 0:w], m[0:h, 0:w]]


def _crossing_number(nb):
    """Number of separate runs of skeleton pixels around each pixel (0->1 changes)."""
    cn = np.zeros(nb[0].shape, np.uint8)
    for i in range(8):
        cn += ((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(np.uint8)
    return cn


def skeletonize(mask, max_steps=MAX_THINNING_STEPS):
    """Zhang-Suen thinning in NumPy. Returns (skeleton_bool, finished).

    `finished` is False if the strokes were too thick to thin within max_steps,
    in which case the result is not a real skeleton and must not be used.
    """
    sk = mask > 0
    for _ in range(max_steps):
        changed = False
        for step in (0, 1):
            n, ne, e, se, s, sw, w, nw = _neighbours(sk)
            total = n + ne + e + se + s + sw + w + nw
            if step == 0:
                extra = ((n * e * s) == 0) & ((e * s * w) == 0)
            else:
                extra = ((n * e * w) == 0) & ((n * s * w) == 0)
            delete = sk & (total >= 2) & (total <= 6) & (_crossing_number([n, ne, e, se, s, sw, w, nw]) == 1) & extra
            if delete.any():
                sk = sk & ~delete
                changed = True
        if not changed:
            return sk, True
    return sk, False


def _node_types(sk):
    """Return (endpoints, branch_points) masks of a skeleton."""
    nb = _neighbours(sk)
    count = sum(nb)
    cn = _crossing_number(nb)
    endpoints = sk & (cn == 1) & (count <= 2)
    branches = sk & (cn >= 3)
    return endpoints, branches


def _junction_pixels(sk, radius):
    """Skeleton pixels where 3 or more separate branches meet.

    Pixel-neighbour rules fail on diagonal lines (stair-steps, or two crossing
    diagonals that leave a small blob), so this counts how many separate
    branches a small circle around each pixel crosses: 3+ means an intersection.
    """
    h, w = sk.shape
    pad = np.pad(cv2.dilate(sk.astype(np.uint8), np.ones((3, 3), np.uint8)), radius)
    steps = int(np.ceil(2 * np.pi * radius / 1.5))
    angles = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    offsets = [(int(round(radius * np.sin(a))), int(round(radius * np.cos(a)))) for a in angles]
    samples = [pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w] for dy, dx in offsets]
    runs = np.zeros((h, w), np.uint8)
    for i in range(len(samples)):
        runs += ((samples[i - 1] == 0) & (samples[i] == 1)).astype(np.uint8)  # 0 -> 1 around the circle
    return sk & (runs >= 3)


def _restore_missing_pieces(thin, original_mask):
    """Zhang-Suen can erase tiny pieces completely; put one pixel back for each."""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(original_mask.astype(np.uint8), connectivity=8)
    present = np.unique(labels[thin])
    for i in range(1, n):
        if i not in present:
            x, y = int(round(centroids[i][0])), int(round(centroids[i][1]))
            ys, xs = np.nonzero(labels[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] == i)
            if len(ys):  # use a pixel that really belongs to the piece
                thin[max(y - 2, 0) + ys[0], max(x - 2, 0) + xs[0]] = True
            else:
                py, px = np.argwhere(labels == i)[0]
                thin[py, px] = True
    return thin


def _prune_short_branches(sk, k):
    """Remove side-branches shorter than k pixels (skeleton "hairs")."""
    if k <= 0:
        return sk
    x = sk.copy()
    for _ in range(k):  # 1. shave k pixels off every free end
        ends, _ = _node_types(x)
        if not ends.any():
            break
        x = x & ~ends
    ends, _ = _node_types(x)  # 2. grow the surviving ends back along the original skeleton
    grow = ends
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(k):
        grow = (cv2.dilate(grow.astype(np.uint8), kernel) > 0) & sk
    pruned = x | grow
    n, labels = cv2.connectedComponents(sk.astype(np.uint8), connectivity=8)
    missing = np.setdiff1d(np.arange(1, n), np.unique(labels[pruned]))
    if len(missing):  # pieces shorter than the pruning length: keep them as they were
        pruned = pruned | np.isin(labels, missing)
    return pruned


def _count_holes(mask):
    """Number of enclosed empty regions of an 8-connected thin mask."""
    inverse = (1 - np.pad(mask.astype(np.uint8), 1)).astype(np.uint8)
    n, _ = cv2.connectedComponents(inverse, connectivity=4)
    return (n - 1) - 1  # minus the "outside" region


def skeleton_analysis(strokes, mask_holes, mask_pieces):
    """Thin the strokes and look for end points, intersections and loops.

    The counts are only reported when they pass a consistency check:
      (a) thinning finished,
      (b) the skeleton has the same number of pieces as the stroke mask,
      (c) it has the same number of holes as the stroke mask,
      (d) the loop count predicted from the end/junction counts (graph rule:
          loops = pieces + sum((degree-2)/2) over all nodes) equals the hole count.
    Fails any of (a)-(c): loops, end points and intersections are withheld; only the
    skeleton length and stroke width (estimates) are still reported.
    Fails only (d): loops are reported, end points and intersections are not.
    """
    result = {"skeleton": None, "length": None, "width": None, "endpoints": None,
              "junctions": None, "loops": None, "status": "failed", "details": ""}
    if cv2.countNonZero(strokes) == 0:
        result["status"] = "not run"
        result["details"] = "no line or curve pixels were found (only dots)"
        return result

    thin, finished = skeletonize(strokes)
    if not finished:
        result["details"] = ("strokes are too thick to thin within %d steps (a filled region, "
                             "or a bad threshold?)" % MAX_THINNING_STEPS)
        return result
    thin = _restore_missing_pieces(thin, strokes)

    area = cv2.countNonZero(strokes)
    width = area / max(int(thin.sum()), 1)
    k = max(4, int(round(PRUNE_WIDTHS * width)))
    thin = _prune_short_branches(thin, k)
    result["skeleton"] = thin
    result["length"] = int(thin.sum())
    result["width"] = area / max(result["length"], 1)

    # --- nodes: merge junction pixels that lie close together into one intersection
    ends, _ = _node_types(thin)
    branches = _junction_pixels(thin, max(4, int(round(1.5 * width))))
    r = max(2, int(round(width)))
    region_mask = cv2.dilate(branches.astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    n_reg, reg_labels, reg_stats, reg_centroids = cv2.connectedComponentsWithStats(
        region_mask.astype(np.uint8), connectivity=8)
    h, w = thin.shape
    junctions, degrees, extra_ends = [], [], []
    for i in range(1, n_reg):
        x, y, bw, bh = (int(v) for v in reg_stats[i, :4])
        y0, y1, x0, x1 = max(y - 2, 0), min(y + bh + 2, h), max(x - 2, 0), min(x + bw + 2, w)
        region = reg_labels[y0:y1, x0:x1] == i
        ring = (cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~region & thin[y0:y1, x0:x1]
        degree = cv2.connectedComponents(ring.astype(np.uint8), connectivity=8)[0] - 1
        degrees.append(degree)
        centre = (int(round(reg_centroids[i][0])), int(round(reg_centroids[i][1])))
        if degree >= 3:
            junctions.append(centre)
        elif degree == 1:
            extra_ends.append(centre)
    free_ends = ends & ~region_mask
    ys, xs = np.nonzero(free_ends)
    endpoints = [(int(a), int(b)) for a, b in zip(xs, ys)] + extra_ends

    # --- consistency checks
    n_lab, lab = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
    sizes = np.bincount(lab.ravel(), minlength=n_lab)[1:]
    pieces_with_length = int((sizes > 1).sum())
    holes_skeleton = _count_holes(thin)
    graph_loops = pieces_with_length + sum((d - 2) / 2 for d in degrees) - 0.5 * len(ys)
    pieces_ok = (n_lab - 1) == mask_pieces
    holes_ok = holes_skeleton == mask_holes
    graph_ok = abs(graph_loops - holes_skeleton) < 1e-9
    result["details"] = (f"pieces: skeleton {n_lab - 1} vs mask {mask_pieces}; "
                         f"holes: skeleton {holes_skeleton} vs mask {mask_holes}; "
                         f"loops predicted from nodes: {graph_loops:g}; short branches under {k} px ignored")
    if pieces_ok and holes_ok:
        result["loops"] = holes_skeleton
        if graph_ok:
            result["status"] = "passed"
            result["endpoints"], result["junctions"] = endpoints, junctions
        else:
            result["status"] = "partly passed"
    return result


# ----------------------------------------------------------------------
# 5. Putting it all together
# ----------------------------------------------------------------------
def _row(group, feature, value, kind, note):
    """One table row. A missing value is always shown as 'Not available' with its reason."""
    if value is None:
        kind = UNAVAILABLE
    return {"group": group, "feature": feature, "value": value, "kind": kind, "note": note}


def extract_features(binary, p):
    """Run every extraction step on a binary image (pattern = white).

    p needs: min_area, max_dot_area. Raises ValueError only if there is no pattern
    at all. A failing optional step never stops the others: its values stay None.
    """
    clean, strokes, dots, noise_count, piece_areas = split_dots_and_strokes(
        binary, p["min_area"], p["max_dot_area"])
    if cv2.countNonZero(clean) == 0:
        raise ValueError(
            "No pattern found after thresholding. Try the 'Flip foreground/background' "
            "option, another thresholding method, or a lower minimum blob area."
        )
    notes = []

    contours, depths, curved = [], [], []
    try:
        contours, depths, curved = find_contours(strokes)
    except Exception as e:
        notes.append(f"Contour detection failed ({type(e).__name__}); contour features are not available.")
        contours = None
    holes = sum(1 for d in depths if d % 2 == 1) if contours is not None else None  # every hole (Random Forest input)

    # For the skeleton and the loop count, tiny speckle holes inside strokes are filled in first.
    solid, n_speckle = strokes, 0
    if contours:
        speckle = [c for c, d in zip(contours, depths) if d % 2 == 1 and cv2.contourArea(c) < SMALL_HOLE_AREA]
        n_speckle = len(speckle)
        if speckle:
            solid = strokes.copy()
            cv2.drawContours(solid, speckle, -1, 255, -1)
    real_holes = holes - n_speckle if holes is not None else None

    sym = None
    try:
        sym = symmetry_scores(clean)
    except Exception as e:
        notes.append(f"Symmetry measurement failed ({type(e).__name__}); symmetry features are not available.")

    ink = cv2.countNonZero(clean) / clean.size
    if len(piece_areas) + (real_holes or 0) > 400 or ink > 0.45:
        notes.append("This image has hundreds of separate pieces or holes, or the pattern covers almost half of it. "
                     "It probably contains noise or a busy background rather than a clean Kolam, so the counts "
                     "below may not describe a Kolam. Try other thresholding settings or a cleaner image.")

    skel = {"skeleton": None, "length": None, "width": None, "endpoints": None, "junctions": None,
            "loops": None, "status": "failed", "details": ""}
    if contours is None:
        skel["details"] = "needs the contour step, which failed"
    else:
        try:
            skel = skeleton_analysis(solid, real_holes, len(piece_areas))
        except Exception as e:
            skel["details"] = f"the skeleton step crashed ({type(e).__name__}: {e})"
            notes.append("Skeleton analysis failed; skeleton-based features are not available.")

    # ---- the 12 numbers used by the Random Forest tab (same definitions as before) ----
    feats = {
        "ink_ratio": cv2.countNonZero(clean) / clean.size,
        "num_dots": len(dots),
        "num_components": len(piece_areas),
        "num_contours": len(contours) if contours is not None else None,
        "num_holes": holes,
        "curve_like_ratio": ((sum(curved) / len(curved)) if curved else 0.0) if contours is not None else None,
    }
    feats.update(sym if sym is not None else {k: None for k in (
        "bbox_aspect", "sym_left_right", "sym_up_down", "sym_rot180", "sym_rot90", "sym_diagonal")})

    # ---- readable table --------------------------------------------------
    rows = []
    g = GROUPS[0]
    rows.append(_row(g, "Candidate dots", len(dots), DETECTED,
                     "Small round blobs not joined to lines (area %d-%d px). Dots touching lines are missed."
                     % (p["min_area"], p["max_dot_area"]) if dots else
                     "None found. If the image has dots, raise 'Max dot area' or check the thresholding."))
    rows.append(_row(g, "Typical dot radius (px)", float(np.median([d[2] for d in dots])) if dots else None,
                     MEASURED, "Median radius of the detected dots." if dots else "No dots were detected."))
    spacing = dot_spacing(dots)
    no_spacing = ("Needs at least 4 detected dots." if len(dots) < 4 else
                  "Too many 'dots' (probably noise) to measure spacing.")
    rows.append(_row(g, "Typical dot spacing (px)", spacing[0] if spacing else None, MEASURED,
                     "Median distance from each dot to its nearest dot." if spacing else no_spacing))
    rows.append(_row(g, "Dot spacing variation (%)", spacing[1] if spacing else None, ESTIMATED,
                     "Low = evenly spaced grid. Missed or extra dots change it." if spacing else no_spacing))

    g = GROUPS[1]
    largest = (max(piece_areas) / sum(piece_areas) * 100) if piece_areas else None
    rows.append(_row(g, "Connected stroke pieces", len(piece_areas), DETECTED,
                     "Separate lines or curves that do not touch (dots excluded)."))
    rows.append(_row(g, "Largest piece (% of stroke pixels)", largest, MEASURED,
                     "100 means the whole pattern is one connected piece." if piece_areas else "No stroke pixels found."))
    rows.append(_row(g, "Contours (outlines)", len(contours) if contours is not None else None, DETECTED,
                     "Outer edges plus hole edges." if contours is not None else "Contour step failed."))
    rows.append(_row(g, "Enclosed regions (holes)", real_holes, DETECTED,
                     ("Empty areas completely surrounded by strokes" +
                      (f"; {n_speckle} tiny speckle holes (under {SMALL_HOLE_AREA} px) ignored." if n_speckle else "."))
                     if real_holes is not None else "Contour step failed."))
    rows.append(_row(g, "Curve-like outlines (%)", feats["curve_like_ratio"] * 100 if curved else None, ESTIMATED,
                     "Heuristic: outlines needing many polygon corners. Complex joined shapes also count."
                     if curved else "No outlines to judge."))
    rows.append(_row(g, "Ink coverage (%)", feats["ink_ratio"] * 100, MEASURED, "Share of the image covered by the pattern."))
    rows.append(_row(g, "Pattern width / height", sym["bbox_aspect"] if sym else None, MEASURED,
                     "Shape of the pattern's bounding box." if sym else "Symmetry step failed."))

    g = GROUPS[2]
    for label, key in [("Left-right mirror", "sym_left_right"), ("Up-down mirror", "sym_up_down"),
                       ("180 degree rotation", "sym_rot180"), ("90 degree rotation", "sym_rot90"),
                       ("Diagonal mirror", "sym_diagonal")]:
        rows.append(_row(g, label, sym[key] if sym else None, ESTIMATED,
                         "Overlap with the flipped/rotated copy: 1 = identical, 0 = none." if sym else "Symmetry step failed."))

    g = GROUPS[3]
    status = skel["status"]
    why = f"Skeleton step: {status}. " + skel["details"]
    rows.append(_row(g, "Skeleton consistency check", status, MEASURED, skel["details"] or "-"))
    rows.append(_row(g, "Skeleton length (px)", skel["length"], ESTIMATED,
                     "Number of centre-line pixels." if skel["length"] is not None else why))
    rows.append(_row(g, "Average stroke width (px)", float(skel["width"]) if skel["width"] is not None else None, ESTIMATED,
                     "Stroke area divided by skeleton length." if skel["width"] is not None else why))
    ok_nodes = skel["endpoints"] is not None
    rows.append(_row(g, "Stroke end points", len(skel["endpoints"]) if ok_nodes else None, ESTIMATED,
                     "Free ends of lines. Passed the consistency check, but can be off by a few on noisy or merged strokes." if ok_nodes else
                     "Not reported: " + (why if status != "partly passed" else "node counts failed the consistency check.")))
    rows.append(_row(g, "Intersections", len(skel["junctions"]) if ok_nodes else None, ESTIMATED,
                     "Points where 3+ branches meet (nearby junctions merged). Passed the consistency check, but strokes that nearly touch can be miscounted." if ok_nodes else
                     "Not reported: " + (why if status != "partly passed" else "node counts failed the consistency check.")))
    rows.append(_row(g, "Closed loops", skel["loops"], DETECTED,
                     "Independent closed cycles in the skeleton; matches the hole count." if skel["loops"] is not None else
                     "Not reported: " + why))

    return {
        "clean": clean, "strokes": strokes, "dots": dots, "noise_count": noise_count,
        "contours": contours if contours is not None else [], "depths": depths, "curved": curved,
        "skeleton": skel["skeleton"], "endpoints": skel["endpoints"] or [], "junctions": skel["junctions"] or [],
        "skeleton_status": status, "features": feats, "rows": rows, "notes": notes,
    }
