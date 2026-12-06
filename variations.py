"""
Pattern Variations: four different versions of one generated Kolam pattern.

This file uses only generation.py (plus the standard library, NumPy and OpenCV). It never
edits the pixels of a picture: every variation is made by changing the SETTINGS of the real
generator (grid size, complexity, symmetry, motif family, seed) and running it again.

The four variations
  Simple    same grid, symmetry, family and seed, lower complexity. The generator takes the
            cells in the same random order for a given seed, so the simple version keeps the
            main motifs of the original and drops secondary ones (inner motifs, dot rings).
  Complex   same, but higher complexity: more cells, inner motifs and dot rings are added.
  Symmetry  same grid, complexity, family and seed, but a different symmetry rule.
  Creative  same grid, complexity and symmetry, but a different motif family and a new seed.

Rules that apply to every variation
  - It must pass all of the generator's own geometric checks, or it is rejected.
  - It must look clearly different from the original and from the other variations
    (see MIN_DIFFERENCE), or it is rejected.
  - A rejected candidate is replaced by the next candidate, up to MAX_ATTEMPTS. If none is
    accepted the variation is reported as "Generation failed" and no picture is returned.

A pattern's settings can be stored inside its PNG (png_with_settings), so a downloaded
pattern can be uploaded again later as the source of new variations (read_png_settings).
"""

import json
import struct
import zlib
from itertools import islice

import cv2
import numpy as np

import generation as G

MAX_ATTEMPTS = 24        # candidates tried for each variation before giving up
MIN_DIFFERENCE = 0.15    # share of ink that must differ from every other picture (see picture_difference)
SETTING_KEYS = ("grid_size", "style", "complexity", "symmetry", "seed")
SYMMETRY_CHOICES = ["Mirror left-right", "Mirror up-down", "Rotation 4-fold",
                    "Mirror both (4-way)", "Rotation 2-fold", "Full (rotation + mirror, 8-way)"]

VARIATION_KINDS = [
    {"kind": "simple", "title": "Simple Version", "filename": "kolam_simple.png",
     "blurb": "Fewer motifs; the main structure and symmetry stay."},
    {"kind": "complex", "title": "Complex Version", "filename": "kolam_complex.png",
     "blurb": "More motifs and extra details on the same design."},
    {"kind": "symmetry", "title": "Symmetry Variation", "filename": "kolam_symmetry.png",
     "blurb": "The same kind of design arranged with a different symmetry."},
    {"kind": "creative", "title": "Creative Variation", "filename": "kolam_creative.png",
     "blurb": "A different mix of motifs on the same grid."},
]


# ----------------------------------------------------------------------
# Settings helpers
# ----------------------------------------------------------------------
def settings_of(pattern):
    """The settings that recreate a pattern made by generation.generate_pattern()."""
    s = pattern["settings"]
    return {"grid_size": s["grid_size"], "style": s["style"], "complexity": s["complexity"],
            "symmetry": s["symmetry"], "seed": pattern["seed"]}


def check_settings(settings):
    """Return a clean copy of the settings, or raise ValueError with a plain message."""
    if not isinstance(settings, dict) or any(k not in settings for k in SETTING_KEYS):
        raise ValueError("The pattern settings are incomplete.")
    clean = {k: settings[k] for k in SETTING_KEYS}
    G.validate_settings(clean["grid_size"], clean["style"], clean["complexity"], clean["symmetry"], clean["seed"])
    return clean


def picture_difference(a, b):
    """Share of the ink that differs between two pictures: 0 = identical, 1 = nothing in common.
    (Pixels that are ink in one picture but not in the other, divided by pixels that are ink in either.)"""
    ink_a, ink_b = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) < 128, cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) < 128
    union = np.logical_or(ink_a, ink_b).sum()
    return float(np.logical_xor(ink_a, ink_b).sum() / union) if union else 0.0


# ----------------------------------------------------------------------
# Candidate settings for each variation, in order of preference
# ----------------------------------------------------------------------
def _new_seed(seed, k):
    return (int(seed) + int(k)) % (G.MAX_SEED + 1)


def _level_steps(complexity, direction):
    """Complexity levels to try, nearest-to-preferred first (2 steps, then 1, 3, 4)."""
    levels = []
    for step in (2, 1, 3, 4):
        level = min(G.MAX_COMPLEXITY, max(G.MIN_COMPLEXITY, complexity + direction * step))
        if level != complexity and level not in levels:
            levels.append(level)
    return levels


def _candidates(kind, src, family, round_no):
    """Yield (settings, note) pairs for one variation, best first. The caller stops after MAX_ATTEMPTS.

    Each variation tries, in order: (1) the change that keeps the design most intact, (2) a fresh
    arrangement or an adjusted complexity, (3) a different family as a last resort. Every note says
    what really changed. round_no shifts the first phase, so "Generate Again" gives a fresh set."""
    c = src["complexity"]
    others = [f for f in G.FAMILIES if f != family]
    if kind in ("simple", "complex"):
        direction = -1 if kind == "simple" else 1
        levels = _level_steps(c, direction)
        for level in levels[round_no:]:  # 1. same seed and style: the main structure is kept
            yield dict(src, complexity=level), (
                f"Complexity {c} to {level}; same grid, symmetry, style and seed, so the main structure stays.")
        base = levels[0] if levels else c
        why = ("already at the simplest level" if kind == "simple" else "already at the highest level") if not levels else None
        for k in range(1, 5):  # 2. a different arrangement in the same family
            yield dict(src, style=family, complexity=base, seed=_new_seed(src["seed"], k + 17 * round_no)), (
                f"The source is {why}, so this is a different arrangement of the same {family} family." if why else
                f"Complexity {base}; a new arrangement of the same {family} family (new seed).")
        for k, new_family in enumerate(others):  # 3. last resort: another family
            yield dict(src, style=new_family, complexity=base, seed=_new_seed(src["seed"], 211 + k + 17 * round_no)), (
                f"The {family} family could not change any further, so this uses the {new_family} family at complexity {base}.")
    elif kind == "symmetry":
        choices = [s for s in SYMMETRY_CHOICES if s != src["symmetry"]]
        shift = round_no % len(choices)
        order = choices[shift:] + choices[:shift]
        for sym in order:  # 1. same seed and style: the same design flavour under a different symmetry rule
            yield dict(src, symmetry=sym), f"Symmetry changed from {src['symmetry']} to {sym}; same grid, complexity and style."
        for level in _level_steps(c, -1)[:2]:  # 2. a full design looks the same under every symmetry, so thin it out
            for sym in order[:3]:
                yield dict(src, symmetry=sym, complexity=level), (
                    f"Symmetry changed to {sym}. Complexity was lowered from {c} to {level} so the symmetry shows.")
        for k, sym in enumerate(order):  # 3. a new arrangement in the same family
            yield dict(src, style=family, symmetry=sym, seed=_new_seed(src["seed"], 307 + k + 17 * round_no)), (
                f"Symmetry changed to {sym} with a new seed.")
        # When dense, self-symmetric motifs look identical under every transform,
        # change the motif family as a clearly stated last resort.
        for k, new_family in enumerate(others):
            sym = order[k % len(order)]
            yield dict(src, style=new_family, symmetry=sym,
                       seed=_new_seed(src["seed"], 503 + 13 * k + 17 * round_no)), (
                f"Symmetry changed to {sym}; motif family also changed to {new_family} "
                "because the original family looked identical under other symmetry rules.")
    elif kind == "creative":
        for k in range(len(others) * 3):
            new_family = others[(round_no + k) % len(others)]
            yield (dict(src, style=new_family, seed=_new_seed(src["seed"], 101 + k + 37 * round_no)),
                   f"Motif family changed from {family} to {new_family}; same grid, complexity and symmetry; new seed.")
    else:
        raise ValueError(f"unknown variation kind {kind!r}")


# ----------------------------------------------------------------------
# The public function
# ----------------------------------------------------------------------
def generate_variations(source_settings, round_no=0):
    """Make the four variations of one pattern.

    source_settings: dict with grid_size, style, complexity, symmetry, seed (see settings_of).
    round_no: 0 for the first set; higher numbers give a fresh set.

    Returns {"original": pattern, "items": [four dicts]}. Every item has kind, title, filename,
    blurb, status ("Valid" or "Generation failed"), valid, image (None when failed), settings,
    description, family and attempts. The original pattern is regenerated from its settings in
    black and white; nothing about it is changed.
    Raises ValueError if the source settings are unsupported or the source fails its own checks."""
    src = check_settings(source_settings)
    original = G.generate_pattern(**src, monochrome=True)
    if not original["valid"]:
        raise ValueError("The source pattern does not pass its own geometric checks.")
    family = original["family"]
    pictures = [original["image"]]  # everything accepted so far; new ones must differ from all of these
    items = []
    for spec in VARIATION_KINDS:
        item = dict(spec, status="Generation failed", valid=False, image=None, settings=None, family=None,
                    attempts=0, description="")
        for settings, note in islice(_candidates(spec["kind"], src, family, round_no), MAX_ATTEMPTS):
            item["attempts"] += 1
            try:
                made = G.generate_pattern(**settings, monochrome=True)
            except ValueError:
                continue
            if made["valid"] and all(picture_difference(made["image"], p) >= MIN_DIFFERENCE for p in pictures):
                item.update(status="Valid", valid=True, image=made["image"], settings=settings_of(made),
                            family=made["family"], description=note)
                pictures.append(made["image"])
                break
        else:
            item["description"] = (f"No valid pattern that is clearly different from the others was found "
                                   f"after {MAX_ATTEMPTS} attempts.")
        items.append(item)
    return {"original": original, "items": items}


# ----------------------------------------------------------------------
# Keeping the settings inside a PNG (so a downloaded pattern can be uploaded again)
# ----------------------------------------------------------------------
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TEXT_KEY = b"KolamGen"


def png_with_settings(png_bytes, settings):
    """Return the same PNG with the pattern's settings stored in a text chunk.
    The picture is not touched; image viewers ignore the extra chunk."""
    if not png_bytes.startswith(PNG_SIGNATURE) or png_bytes[12:16] != b"IHDR":
        raise ValueError("Not a PNG file.")
    text = json.dumps({k: settings[k] for k in SETTING_KEYS}, separators=(",", ":")).encode("ascii")
    body = TEXT_KEY + b"\x00" + text
    chunk = struct.pack(">I", len(body)) + b"tEXt" + body + struct.pack(">I", zlib.crc32(b"tEXt" + body) & 0xFFFFFFFF)
    end_of_ihdr = 8 + 4 + 4 + 13 + 4  # signature + length + type + data + crc
    return png_bytes[:end_of_ihdr] + chunk + png_bytes[end_of_ihdr:]


def read_png_settings(data):
    """Return the settings stored by png_with_settings, or None if the file has none (or they are
    damaged or unsupported). Never raises for bad input."""
    try:
        if not data.startswith(PNG_SIGNATURE):
            return None
        pos = 8
        while pos + 12 <= len(data):
            length, kind = struct.unpack(">I4s", data[pos:pos + 8])
            body = data[pos + 8:pos + 8 + length]
            crc = data[pos + 8 + length:pos + 12 + length]
            if len(body) < length or len(crc) < 4:
                return None  # truncated file
            if kind == b"tEXt" and body.startswith(TEXT_KEY + b"\x00"):
                if struct.unpack(">I", crc)[0] != zlib.crc32(kind + body) & 0xFFFFFFFF:
                    return None
                stored = json.loads(body[len(TEXT_KEY) + 1:].decode("ascii"))
                return check_settings(stored) if isinstance(stored, dict) else None
            if kind in (b"IDAT", b"IEND"):
                return None
            pos += 12 + length
    except (ValueError, UnicodeDecodeError, struct.error, TypeError, KeyError):
        return None
    return None


def png_matches_settings(data, settings):
    """Verify a saved PNG against its seed-generated geometry in 1x or high-res 2x."""
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        return False
    try:
        for mono in (False, True):
            standard = G.generate_pattern(**settings, monochrome=mono)["image"]
            if standard.shape == picture.shape and np.array_equal(standard, picture):
                return True
            # Only calculate the 2x canvas when the dimensions match.
            if (picture.shape[0] == standard.shape[0] * 2 and
                    picture.shape[1] == standard.shape[1] * 2):
                high = G.generate_high_resolution(settings, scale=2, monochrome=mono)
                if np.array_equal(high, picture):
                    return True
    except (ValueError, TypeError, KeyError):
        return False
    return False
