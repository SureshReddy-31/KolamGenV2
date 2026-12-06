"""
Rule-based Kolam-style pattern generation (OpenCV + NumPy only).

This file is STANDALONE: it imports nothing from the rest of the project (not the
reconstruction or feature-extraction modules), so it can be used and tested on its own.

How a pattern is made
  1. Put an n x n grid of dots on the canvas.
  2. Pick a motif family (STYLES). A motif is a fixed shape rule such as "a diamond
     through the four edge midpoints of a grid cell" or "a ring around a dot".
  3. Group the cells (or dots) into symmetry "orbits": a cell and all its mirrored or
     rotated copies. The complexity level says how many orbits receive a motif, and
     whether smaller inner motifs and dot rings are added. The random seed only chooses
     WHICH orbits are used (and which shape in "Mixed shapes").
  4. Draw the chosen motif in one cell of each orbit and copy it with the symmetry
     transforms, so the result follows the chosen symmetry by construction.
  5. Render with OpenCV and run geometric checks (see validate_pattern).

What the checks mean (and do not mean)
  The checks are GEOMETRIC only: everything is inside the image, the strokes keep clear
  of the dots, and the picture really matches the chosen symmetry. Passing them does NOT
  make a pattern an authentic, traditional or culturally valid Kolam. Real Kolams follow
  more rules (for example lines that loop around every dot) which are not checked here.
"""

import hashlib
import math
from functools import lru_cache

import cv2
import numpy as np

# ----------------------------------------------------------------------
# Supported settings
# ----------------------------------------------------------------------
MIN_GRID, MAX_GRID = 3, 15
MIN_COMPLEXITY, MAX_COMPLEXITY = 1, 5
MAX_PATTERNS = 6
MAX_SEED = 2_000_000_000

SYMMETRIES = ["None", "Mirror left-right", "Mirror up-down", "Mirror both (4-way)",
              "Rotation 2-fold", "Rotation 4-fold", "Full (rotation + mirror, 8-way)"]
FAMILIES = ["Diamonds", "Circles", "Stars", "Arcs", "Rings", "Mixed shapes", "Flowers", "Rounded loops", "Petal weave"]
STYLES = ["Any"] + FAMILIES   # "Any" lets the seed pick the family, so one setting gives variety

# Colours are BGR (OpenCV order): background, lines, dots
BACKGROUND, LINE_COLOR, DOT_COLOR = (245, 245, 245), (40, 40, 40), (0, 0, 200)

# complexity -> share of cell/dot orbits that get a motif, share of those that also get a
# smaller inner motif, and share of dots that get a ring (shape styles only)
COMPLEXITY = {
    1: {"cells": 0.25, "inner": 0.0, "rings": 0.0},
    2: {"cells": 0.45, "inner": 0.0, "rings": 0.0},
    3: {"cells": 0.70, "inner": 0.0, "rings": 0.35},
    4: {"cells": 1.00, "inner": 0.42, "rings": 0.25},
    5: {"cells": 1.00, "inner": 0.72, "rings": 0.40},
}

MIN_CLEARANCE = 0.15          # strokes must stay this far (in grid units) from every dot
SYMMETRY_PASS_LEVEL = 0.90    # picture vs its flipped/rotated copy (overlap) must reach this (see check_symmetry)
SYMMETRY_TOLERANCE_PX = 2     # drawing is only symmetric to about 2 px (thick curves are not rotation-exact)
RING_RADIUS, OUTER_RING_RADIUS = 0.22, 0.38

DISCLAIMER = (
    "Passing the geometric checks (inside the image, matches the chosen symmetry, clear of the dots) does not "
    "make these traditional or authentic Kolams. They are simple decorative patterns inspired by Kolam dot grids."
)


# ----------------------------------------------------------------------
# Settings validation
# ----------------------------------------------------------------------
def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def validate_settings(grid_size, style, complexity, symmetry, seed=0):
    """Raise ValueError with a plain message if any setting is not supported."""
    if not _is_int(grid_size) or not MIN_GRID <= grid_size <= MAX_GRID:
        raise ValueError(f"Grid size must be a whole number from {MIN_GRID} to {MAX_GRID} (got {grid_size!r}).")
    if style not in STYLES:
        raise ValueError(f"Unsupported style {style!r}. Supported: {', '.join(STYLES)}.")
    if not _is_int(complexity) or not MIN_COMPLEXITY <= complexity <= MAX_COMPLEXITY:
        raise ValueError(f"Complexity must be a whole number from {MIN_COMPLEXITY} to {MAX_COMPLEXITY} (got {complexity!r}).")
    if symmetry not in SYMMETRIES:
        raise ValueError(f"Unsupported symmetry {symmetry!r}. Supported: {', '.join(SYMMETRIES)}.")
    if not _is_int(seed) or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Seed must be a whole number from 0 to {MAX_SEED} (got {seed!r}).")


# ----------------------------------------------------------------------
# Symmetry
# ----------------------------------------------------------------------
def _transforms(symmetry, n):
    """Functions that map points (N x 2 arrays of x, y in dot units) to their symmetric copies."""
    m = n - 1
    ident = lambda p: p
    flip_lr = lambda p: np.column_stack((m - p[:, 0], p[:, 1]))
    flip_ud = lambda p: np.column_stack((p[:, 0], m - p[:, 1]))
    rot90 = lambda p: np.column_stack((m - p[:, 1], p[:, 0]))
    rot180 = lambda p: np.column_stack((m - p[:, 0], m - p[:, 1]))
    rot270 = lambda p: np.column_stack((p[:, 1], m - p[:, 0]))
    diag = lambda p: np.column_stack((p[:, 1], p[:, 0]))
    anti = lambda p: np.column_stack((m - p[:, 1], m - p[:, 0]))
    return {
        "None": [ident],
        "Mirror left-right": [ident, flip_lr],
        "Mirror up-down": [ident, flip_ud],
        "Mirror both (4-way)": [ident, flip_lr, flip_ud, rot180],
        "Rotation 2-fold": [ident, rot180],
        "Rotation 4-fold": [ident, rot90, rot180, rot270],
        "Full (rotation + mirror, 8-way)": [ident, rot90, rot180, rot270, flip_lr, flip_ud, diag, anti],
    }[symmetry]


# The same symmetries written as plain image flips/rotations. Used ONLY by the checker, so the
# check does not rely on the transform functions above.
_IMAGE_OPS = {
    "Mirror left-right": [lambda a: a[:, ::-1]],
    "Mirror up-down": [lambda a: a[::-1, :]],
    "Mirror both (4-way)": [lambda a: a[:, ::-1], lambda a: a[::-1, :], lambda a: a[::-1, ::-1]],
    "Rotation 2-fold": [lambda a: a[::-1, ::-1]],
    "Rotation 4-fold": [lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3)],
    "Full (rotation + mirror, 8-way)": [lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3),
                                        lambda a: a[:, ::-1], lambda a: a[::-1, :], lambda a: a.T,
                                        lambda a: a.T[::-1, ::-1]],
}


# ----------------------------------------------------------------------
# Motifs: each returns a list of (points, closed) in dot units (x right, y down)
# ----------------------------------------------------------------------
def _circle(cx, cy, r, steps=48):
    t = np.linspace(0, 2 * math.pi, steps, endpoint=False)
    return [(np.column_stack((cx + r * np.cos(t), cy + r * np.sin(t))), True)]


def _quarter_arc(cx, cy, qx, qy, r, steps=16):
    """Quarter circle around (cx, cy) in the quadrant that points to (qx, qy), each -1 or +1."""
    t = np.linspace(0, math.pi / 2, steps)
    return (np.column_stack((cx + r * qx * np.cos(t), cy + r * qy * np.sin(t))), False)


def _cell_motif(shape, cx, cy, scale=1.0):
    """A motif inside the grid cell whose top-left dot is (cx, cy). scale 1 touches the four
    edge midpoints; scale 0.5 is a smaller copy around the same centre."""
    mx, my, h = cx + 0.5, cy + 0.5, 0.5 * scale
    if shape == "petal_weave":
        # One smooth, closed fourfold curve per cell; tucked away from corner dots.
        t = np.linspace(0.0, 2 * np.pi, 80, endpoint=False)
        radius = h * (0.77 + 0.19 * np.cos(4 * t))
        return [(np.column_stack((mx + radius * np.cos(t), my + radius * np.sin(t))), True)]
    if shape == "flower":
        # A smooth four-petal rose, fully inside one cell, with no open ends.
        t = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        radius = 0.86 * h * np.cos(2 * t)
        return [(np.column_stack((mx + radius * np.cos(t), my + radius * np.sin(t))), True)]
    if shape == "rounded_loop":
        # Rounded-square loop with smooth joins and a generous dot clearance.
        t = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        a, b = np.cos(t), np.sin(t)
        x = np.sign(a) * np.sqrt(np.abs(a))
        y = np.sign(b) * np.sqrt(np.abs(b))
        return [(np.column_stack((mx + 0.80 * h * x, my + 0.80 * h * y)), True)]
    if shape == "diamond":
        return [(np.array([[mx + h, my], [mx, my + h], [mx - h, my], [mx, my - h]]), True)]
    if shape == "circle":
        return _circle(mx, my, h)
    if shape == "star":  # four arcs that bend in towards the centre (cusps at the edge midpoints)
        arcs = []
        for sx, sy in ((1, -1), (-1, -1), (-1, 1), (1, 1)):
            t = np.linspace(0, math.pi / 2, 16)
            arcs.append((np.column_stack((mx + h * sx - h * sx * np.sin(t), my + h * sy - h * sy * np.cos(t))), False))
        return arcs
    if shape in ("arcs0", "arcs1"):  # two quarter arcs around opposite corner dots
        r = h
        if shape == "arcs0":
            return [_quarter_arc(cx, cy, 1, 1, r), _quarter_arc(cx + 1, cy + 1, -1, -1, r)]
        return [_quarter_arc(cx + 1, cy, -1, 1, r), _quarter_arc(cx, cy + 1, 1, -1, r)]
    raise ValueError(f"unknown motif {shape!r}")


# ----------------------------------------------------------------------
# Building the pattern geometry
# ----------------------------------------------------------------------
@lru_cache(maxsize=96)
def _cached_orbit_indices(n, symmetry, kind):
    """Precompute symmetry groups once per grid/symmetry, shared by gallery and variations.

    Integer point coordinates avoid repeatedly allocating NumPy arrays inside Python loops.
    """
    m = n - 1
    if kind == 'dots':
        points = [(x, y) for y in range(n) for x in range(n)]
        unit = 1
    else:
        points = [(2*x + 1, 2*y + 1) for y in range(n - 1) for x in range(n - 1)]
        unit = 2
    edge = m * unit
    operations = {
        'None': (lambda x,y: (x,y),),
        'Mirror left-right': (lambda x,y: (x,y),lambda x,y: (edge-x,y)),
        'Mirror up-down': (lambda x,y: (x,y),lambda x,y: (x,edge-y)),
        'Mirror both (4-way)': (lambda x,y: (x,y),lambda x,y: (edge-x,y),lambda x,y: (x,edge-y),lambda x,y: (edge-x,edge-y)),
        'Rotation 2-fold': (lambda x,y: (x,y),lambda x,y: (edge-x,edge-y)),
        'Rotation 4-fold': (lambda x,y: (x,y),lambda x,y: (edge-y,x),lambda x,y: (edge-x,edge-y),lambda x,y: (y,edge-x)),
        'Full (rotation + mirror, 8-way)': (lambda x,y: (x,y),lambda x,y: (edge-y,x),lambda x,y: (edge-x,edge-y),lambda x,y: (y,edge-x),lambda x,y: (edge-x,y),lambda x,y: (x,edge-y),lambda x,y: (y,x),lambda x,y: (edge-y,edge-x)),
    }[symmetry]
    buckets = {}
    for i, (x,y) in enumerate(points):
        key = min(f(x,y) for f in operations)
        buckets.setdefault(key, []).append(i)
    return tuple(tuple(group) for group in buckets.values())


def _orbits(points, transforms, scale):
    """Group points (N x 2) into symmetry orbits. Returns a list of index lists."""
    groups = {}
    for i, p in enumerate(points):
        arr = np.array([p], float)
        key = min(tuple(np.round(f(arr)[0] * scale).astype(int).tolist()) for f in transforms)
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def _coherent_orbit_order(orbits, centres, n, rng):
    """Choose motifs in smooth, radial bands instead of isolated random cells.

    The ranking is fixed for a seed, so raising complexity only adds motifs;
    symmetry is preserved because whole orbits are selected together.
    """
    centre = (n - 1) / 2.0
    representative = np.array([centres[group[0]] for group in orbits], dtype=float)
    radius = np.linalg.norm(representative - centre, axis=1) / max(centre * 1.4142, 1)
    preferred_radius = float(rng.uniform(.22, .68))
    angle = np.arctan2(representative[:, 1] - centre, representative[:, 0] - centre)
    # Small random perturbations avoid an artificial perfect band.
    score = (np.abs(radius - preferred_radius)
             + 0.075 * np.sin(4 * angle + float(rng.uniform(0, 6.283)))
             + rng.random(len(orbits)) * 0.15)
    return np.argsort(score, kind="stable")


def _signature(points):
    return tuple(sorted(map(tuple, np.round(np.asarray(points) * 200).astype(int).tolist())))


def build_polylines(grid_size, style, complexity, symmetry, seed):
    """Create the strokes of one pattern. Returns (polylines, info) with polylines as a
    list of (points, closed) in dot units, and info holding simple counts."""
    n = grid_size
    rng = np.random.default_rng(seed)
    if style == "Any":  # the seed picks the family
        style = FAMILIES[int(rng.integers(len(FAMILIES)))]
    tf = _transforms(symmetry, n)
    par = COMPLEXITY[complexity]
    base = []                      # (points, closed) drawn once, before copying by symmetry
    cell_shape = {}                # (cx, cy) -> outer shape, for every cell that carries a motif

    cells = [(cx, cy) for cy in range(n - 1) for cx in range(n - 1)]
    cell_centres = [(cx + 0.5, cy + 0.5) for cx, cy in cells]
    dots = [(x, y) for y in range(n) for x in range(n)]

    if style == "Rings":
        orbits = _cached_orbit_indices(n, symmetry, "dots")
        chosen = [orbits[i] for i in _coherent_orbit_order(orbits, dots, n, rng)[:max(1, math.ceil(par["cells"] * len(orbits)))]]
        n_inner = math.ceil(par["inner"] * len(chosen)) if par["inner"] else 0
        for k, orbit in enumerate(chosen):
            x, y = dots[orbit[0]]
            base += _circle(x, y, RING_RADIUS)
            if k < n_inner:
                base += _circle(x, y, OUTER_RING_RADIUS)
        info = {"cell_motifs": 0, "dot_rings": sum(len(o) for o in chosen)}
    else:
        orbits = _cached_orbit_indices(n, symmetry, "cells")
        order = _coherent_orbit_order(orbits, cell_centres, n, rng)
        chosen = [orbits[i] for i in order[:max(1, math.ceil(par["cells"] * len(orbits)))]]
        n_inner = math.ceil(par["inner"] * len(chosen)) if par["inner"] else 0
        for k, orbit in enumerate(chosen):
            cx, cy = cells[orbit[0]]
            if style == "Mixed shapes":
                shape = ("diamond", "circle", "star")[int(rng.integers(3))]
            elif style == "Arcs":
                shape = ("arcs0", "arcs1")[int(rng.integers(2))]
            else:
                shape = {"Diamonds": "diamond", "Circles": "circle", "Stars": "star",
                         "Flowers": "flower", "Rounded loops": "rounded_loop", "Petal weave": "petal_weave"}[style]
            base += _cell_motif(shape, cx, cy, 1.0)
            if k < n_inner:
                base += _cell_motif(shape, cx, cy, 0.37)
            for i in orbit:
                cell_shape[cells[i]] = shape if shape in ("diamond", "circle", "star", "flower", "rounded_loop", "petal_weave") else "arcs"
        # dot rings (not for circles, which pass too close to the dots, nor for arcs)
        n_rings = 0
        if par["rings"] and style in ("Diamonds", "Stars", "Mixed shapes"):
            dot_orbits = _cached_orbit_indices(n, symmetry, "dots")
            pick = rng.permutation(len(dot_orbits))[:max(1, math.ceil(par["rings"] * len(dot_orbits)))]
            for oi in pick:
                orbit = dot_orbits[oi]
                x, y = dots[orbit[0]]
                near = [(x - 1, y - 1), (x, y - 1), (x - 1, y), (x, y)]  # the cells that touch this dot
                if any(cell_shape.get(c) == "circle" for c in near):
                    continue  # a ring would cross the neighbouring circle (same answer for the whole orbit)
                base += _circle(x, y, RING_RADIUS)  # copied to the other dots of the orbit by symmetry
                n_rings += len(orbit)
        info = {"cell_motifs": len(cell_shape), "dot_rings": n_rings}

    # copy every base stroke with every symmetry transform, dropping exact duplicates
    seen, polylines = set(), []
    for pts, closed in base:
        for f in tf:
            moved = f(pts)
            sig = _signature(moved)
            if sig not in seen:
                seen.add(sig)
                polylines.append((moved, closed))
    return polylines, info


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------
@lru_cache(maxsize=16)
def _layout(n):
    spacing = max(55, 600 // n)
    return {"spacing": spacing, "size": spacing * n, "margin": (spacing - 1) / 2,
            "thickness": int(np.clip(round(spacing * 0.07), 3, 10)), "dot_r": int(np.clip(spacing * 0.1, 4, 10))}


def _px(points, lay):
    return lay["margin"] + np.asarray(points, float) * lay["spacing"]


def _draw_strokes(canvas, polylines, lay, color):
    for pts, closed in polylines:
        fixed = np.round(_px(pts, lay) * 16).astype(np.int32).reshape(-1, 1, 2)  # 1/16 pixel steps
        cv2.polylines(canvas, [fixed], closed, color, lay["thickness"], cv2.LINE_AA, shift=4)


def render_pattern(polylines, grid_size, monochrome=False, scale=1):
    """Rasterize source geometry at 1x or 2x; high-res re-renders vectors, not upscales pixels."""
    if scale not in (1, 2):
        raise ValueError("Rendering scale must be 1 or 2.")
    lay = _layout(grid_size)
    if scale != 1:
        lay = {"spacing": lay["spacing"] * scale,
               "size": lay["size"] * scale,
               "margin": lay["margin"] * scale,
               "thickness": lay["thickness"] * scale,
               "dot_r": lay["dot_r"] * scale}
    background = (255, 255, 255) if monochrome else BACKGROUND
    line = (0, 0, 0) if monochrome else LINE_COLOR
    dot = (0, 0, 0) if monochrome else DOT_COLOR
    img = np.full((lay["size"], lay["size"], 3), background, np.uint8)
    _draw_strokes(img, polylines, lay, line)
    for y in range(grid_size):
        for x in range(grid_size):
            cx, cy = _px([x, y], lay)
            cv2.circle(img, (int(round(cx * 16)), int(round(cy * 16))), lay["dot_r"] * 16, dot, -1, cv2.LINE_AA, shift=4)
    return img


def generate_high_resolution(settings, scale=2, monochrome=False):
    """Regenerate the exact vector strokes and draw them at higher resolution."""
    validate_settings(**settings)
    polylines, _ = build_polylines(**settings)
    return render_pattern(polylines, settings["grid_size"], monochrome=monochrome, scale=scale)


def _stroke_mask(polylines, grid_size):
    lay = _layout(grid_size)
    canvas = np.zeros((lay["size"], lay["size"]), np.uint8)
    _draw_strokes(canvas, polylines, lay, 255)
    return canvas > 127


# ----------------------------------------------------------------------
# Geometric checks
# ----------------------------------------------------------------------
def _densify(polylines, step=0.08):
    """Sample all segments in one vectorized NumPy operation (fast validation)."""
    segments = []
    for pts, closed in polylines:
        pts = np.asarray(pts, dtype=float)
        if len(pts) < 2:
            continue
        if closed:
            pts = np.vstack((pts, pts[:1]))
        segments.append(np.stack((pts[:-1], pts[1:]), axis=1))
    if not segments:
        return np.empty((0, 2), dtype=float)
    segments = np.concatenate(segments, axis=0)
    length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    repeats = np.maximum(2, np.ceil(length / step).astype(int) + 1)
    idx = np.repeat(np.arange(len(repeats)), repeats)
    starts = np.repeat(np.cumsum(repeats) - repeats, repeats)
    fractions = (np.arange(len(idx)) - starts) / (repeats[idx] - 1)
    return segments[idx, 0] + fractions[:, None] * (segments[idx, 1] - segments[idx, 0])


def check_bounds(polylines, grid_size):
    """Every stroke (including its thickness) and every dot must lie inside the image."""
    lay = _layout(grid_size)
    pts = _px(np.concatenate([np.asarray(p) for p, _ in polylines], axis=0), lay) if polylines else np.empty((0, 2))
    if not len(pts):
        return False, "there are no strokes"
    half = lay["thickness"] / 2 + 1
    lo, hi = pts.min(axis=0) - half, pts.max(axis=0) + half
    dot_lo, dot_hi = lay["margin"] - lay["dot_r"], lay["margin"] + (grid_size - 1) * lay["spacing"] + lay["dot_r"]
    ok = bool(np.all(lo >= 0) and np.all(hi <= lay["size"] - 1) and dot_lo >= 0 and dot_hi <= lay["size"] - 1)
    return ok, f"strokes span {lo.min():.0f} to {hi.max():.0f} px inside a {lay['size']} px image"


def check_clearance(polylines, grid_size):
    """No stroke may run through or touch a dot: the nearest dot to every stroke point must be
    at least MIN_CLEARANCE grid units away."""
    pts = _densify(polylines)
    if not len(pts):
        return False, "there are no strokes"
    nearest = np.clip(np.round(pts), 0, grid_size - 1)  # the dots sit on whole numbers
    worst = float(np.linalg.norm(pts - nearest, axis=1).min())
    return worst >= MIN_CLEARANCE, f"closest a stroke gets to a dot is {worst:.2f} of a grid step (needs at least {MIN_CLEARANCE})"


def check_symmetry(mask, symmetry):
    """Compare the stroke picture with its flipped/rotated copies (overlap, 1 = identical)."""
    if symmetry == "None":
        return True, "no symmetry was requested, so nothing to check"
    # Thick anti-aliased curves are only pixel-symmetric to about 2 px, so both pictures are thickened by
    # that much first. In tests, correct patterns scored 0.95 or more and wrongly claimed symmetries 0.79 or less,
    # so the limit sits between them. This catches wrong or missing symmetric copies, not single-pixel details.
    size = 2 * SYMMETRY_TOLERANCE_PX + 1
    kernel = np.ones((size, size), np.uint8)
    base = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    worst = 1.0
    for op in _IMAGE_OPS[symmetry]:
        other = cv2.dilate(np.ascontiguousarray(op(mask)).astype(np.uint8), kernel) > 0
        union = np.logical_or(base, other).sum()
        worst = min(worst, float(np.logical_and(base, other).sum() / union) if union else 1.0)
    return worst >= SYMMETRY_PASS_LEVEL, f"lowest overlap with a flipped/rotated copy is {worst:.3f} (needs at least {SYMMETRY_PASS_LEVEL})"


def validate_pattern(polylines, image, grid_size, symmetry):
    """Run all geometric checks. Returns a list of {"check", "passed", "detail"}."""
    lay = _layout(grid_size)
    ok_b, d_b = check_bounds(polylines, grid_size)
    ok_c, d_c = check_clearance(polylines, grid_size)
    ok_s, d_s = check_symmetry(_stroke_mask(polylines, grid_size), symmetry)
    well_formed = (image.shape == (lay["size"], lay["size"], 3) and image.dtype == np.uint8
                   and int((image != image[0, 0]).any(axis=2).sum()) > 0)
    return [
        {"check": "Strokes and dots are inside the image", "passed": ok_b, "detail": d_b},
        {"check": "Strokes keep clear of the dots", "passed": ok_c, "detail": d_c},
        {"check": "Picture matches the chosen symmetry", "passed": ok_s, "detail": d_s},
        {"check": "Image is well-formed and not blank", "passed": bool(well_formed),
         "detail": f"{lay['size']} x {lay['size']} pixels, 3 colour channels"},
    ]


# ----------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------
def generate_pattern(grid_size, style, complexity, symmetry, seed, monochrome=False):
    """Make one pattern. Returns a dict with the image, its settings, geometric checks and a
    plain description. Raises ValueError for unsupported settings."""
    validate_settings(grid_size, style, complexity, symmetry, seed)
    family = FAMILIES[int(np.random.default_rng(seed).integers(len(FAMILIES)))] if style == "Any" else style
    polylines, info = build_polylines(grid_size, style, complexity, symmetry, seed)
    image = render_pattern(polylines, grid_size, monochrome=monochrome)
    checks = validate_pattern(polylines, image, grid_size, symmetry)
    sym_text = "no symmetry" if symmetry == "None" else f"{symmetry} symmetry"
    parts = [f"{info['cell_motifs']} cell motifs"] if info["cell_motifs"] else []
    if info["dot_rings"]:
        parts.append(f"{info['dot_rings']} dot rings")
    return {
        "image": image, "seed": int(seed), "family": family, "checks": checks, "valid": all(c["passed"] for c in checks),
        "settings": {"grid_size": grid_size, "style": style, "complexity": complexity, "symmetry": symmetry},
        "description": f"{grid_size} x {grid_size} dots, {sym_text}, complexity {complexity}, seed {seed}",
        "motifs": ", ".join(parts) if parts else "no motifs", "strokes": len(polylines),
    }


def generate_gallery(grid_size, style, complexity, symmetry, first_seed=0, count=4):
    """Make up to `count` DIFFERENT patterns from consecutive seeds (same settings).

    Patterns whose picture is identical to an earlier one are skipped, and a pattern that fails a
    geometric check is skipped and counted. Returns {"patterns", "skipped_duplicate", "skipped_failed", "note"}."""
    validate_settings(grid_size, style, complexity, symmetry, first_seed)
    if not _is_int(count) or not 1 <= count <= MAX_PATTERNS:
        raise ValueError(f"Number of patterns must be a whole number from 1 to {MAX_PATTERNS} (got {count!r}).")
    patterns, seen, dup, failed, seed = [], set(), 0, 0, int(first_seed)
    for _ in range(count * 25):  # a hard limit, so tiny grids cannot loop forever
        if len(patterns) == count or seed > MAX_SEED:
            break
        result = generate_pattern(grid_size, style, complexity, symmetry, seed)
        seed += 1
        digest = hashlib.sha1(result["image"].tobytes()).hexdigest()
        if digest in seen:
            dup += 1
        elif not result["valid"]:
            failed += 1
        else:
            seen.add(digest)
            patterns.append(result)
    note = ""
    if len(patterns) < count:
        note = (f"Only {len(patterns)} different pattern(s) could be made with these settings (a small grid, low "
                "complexity and strong symmetry leave few possibilities). Try a larger grid or higher complexity.")
    if failed:
        note += f" {failed} pattern(s) failed a geometric check and were left out."
    return {"patterns": patterns, "skipped_duplicate": dup, "skipped_failed": failed, "note": note.strip()}
