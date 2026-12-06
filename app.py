"""
KOLAM GEN - reconstruct Kolam images and generate new Kolam-inspired designs.

Run with:   streamlit run app.py

This file holds the interface and the image preprocessing. The other work lives in:
  feature_extraction.py  finds dots, strokes and loops in the image
  reconstruction.py      redraws the Kolam as a clean black-and-white picture
  generation.py          creates new patterns (it does not use the other files)
"""

import os

import cv2
import numpy as np
import streamlit as st

from feature_extraction import extract_features
from generation import DISCLAIMER, SYMMETRIES, STYLES, generate_gallery, generate_high_resolution
from reconstruction import reconstruct_kolam
from reference_kolam import extract_ink as extract_reference_ink, variants as reference_variants, render as render_reference
from sikku_engine import STYLES as SIKKU_STYLES, generate_sikku_gallery, render_sikku
from kolam_generator import generate_kolam_gallery, RENDER_STYLES
from kolam_renderer import render_kolam
from traditional_kolam import generate as generate_traditional_kolam, FAMILIES as TRADITIONAL_FAMILIES, APPEARANCES as TRADITIONAL_APPEARANCES
from template_kolam import generate as generate_template_kolam, STYLES as TEMPLATE_STYLES
from seven_styles import STYLES as SEVEN_STYLES, APPEARANCES as SEVEN_APPEARANCES, generate as generate_seven_style, reference_image as seven_reference_image
from variations import (generate_variations, png_with_settings, read_png_settings,
                        png_matches_settings, settings_of)

# ----------------------------------------------------------------------
# 1. SETTINGS AND CONSTANTS
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_images")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
MAX_FILE_MB = 30  # larger files are rejected with a friendly message
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Colours are BGR (OpenCV order): (background, lines, dots)


# ----------------------------------------------------------------------
# 2. IMAGE PROCESSING AND ANALYSIS
# ----------------------------------------------------------------------
def decode_image(data):
    """Turn raw file bytes (JPG/PNG) into an OpenCV BGR image.

    The bytes are only read, never changed, so the uploaded original stays intact.
    """
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"The file is larger than {MAX_FILE_MB} MB. Please use a smaller image.")
    arr = np.frombuffer(data, dtype=np.uint8)
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        raise ValueError("This file could not be read as an image. Please upload a valid JPG or PNG.")
    if data[:8] == PNG_SIGNATURE:  # transparent PNG: place it on white (otherwise it turns black)
        raw = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.dtype == np.uint8:
            alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
            img = (raw[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return img


def read_image_file(path):
    """Read an image from disk (works with any Windows path)."""
    with open(path, "rb") as f:
        return decode_image(f.read())


def otsu_binary(blurred):
    """Global Otsu threshold. Returns a mask with the pattern (the smaller part) in white."""
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.bitwise_not(binary) if np.mean(binary) > 127 else binary


def pattern_is_dark(gray):
    """Guess if the pattern is darker (True) or lighter (False) than its surroundings.

    The surroundings are estimated with a median filter on a small copy, which
    wipes out thin lines.
    """
    small = cv2.resize(gray, (100, 100), interpolation=cv2.INTER_AREA)
    background = cv2.resize(cv2.medianBlur(small, 15), (gray.shape[1], gray.shape[0]))
    diff = gray.astype(np.int16) - background.astype(np.int16)
    return int((diff < -15).sum()) > int((diff > 15).sum())


def adaptive_binary(blurred):
    """Adaptive (local) threshold: copes with shadows and uneven lighting.

    OpenCV's adaptive threshold finds marks that are darker than their
    neighbourhood, so a light pattern on a dark floor is inverted first.
    """
    src = blurred if pattern_is_dark(blurred) else cv2.bitwise_not(blurred)
    binary = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
    return cv2.bitwise_not(binary) if np.mean(binary) > 127 else binary


def otsu_was_fooled(otsu_mask, grid=4, limit=0.6):
    """True if some image block is mostly 'pattern' in the Otsu result.

    A thin-line Kolam never fills a whole block, so this means shadows or uneven
    lighting fooled the single global threshold.
    """
    h, w = otsu_mask.shape
    for i in range(grid):
        for j in range(grid):
            block = otsu_mask[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid]
            if block.mean() / 255 > limit:
                return True
    return False


def choose_method(blurred, p):
    """Return 'otsu' or 'adaptive'. In 'auto' mode, Otsu is used unless it was fooled."""
    if p["method"] == "auto":
        return "adaptive" if otsu_was_fooled(otsu_binary(blurred)) else "otsu"
    return p["method"]


def preprocess(img, p):
    """Resize -> grayscale -> noise reduction -> thresholding.

    Returns (resized_bgr, gray, blurred, binary). In `binary`, the kolam
    pattern is white (255) and the background is black (0). The input image
    is never modified (every step makes a new array).
    """
    h, w = img.shape[:2]
    if min(h, w) < 32:
        raise ValueError("Image is too small (minimum 32 pixels on each side).")
    scale = p["max_side"] / max(h, w)
    if scale < 1:  # only shrink big images, never enlarge
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if p.get("enhance_contrast", False):
        # Local contrast correction improves faint rice-flour strokes on stone.
        gray = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray)
    k = p["blur"]
    blurred = cv2.GaussianBlur(gray, (k, k), 0)  # noise reduction

    method = choose_method(blurred, p)
    binary = otsu_binary(blurred) if method == "otsu" else adaptive_binary(blurred)
    if p["flip"]:  # manual override (the "Swap light and dark" option)
        binary = cv2.bitwise_not(binary)
    return img, gray, blurred, binary


def analyze(img, p):
    """Preprocess the image, then run feature extraction (see feature_extraction.py)."""
    img, gray, blurred, binary = preprocess(img, p)
    result = extract_features(binary, p)
    return {"image": img, "gray": gray, "blurred": blurred, "binary": binary, **result}


# ----------------------------------------------------------------------
# 3. OPTIONAL EXAMPLE IMAGES
# ----------------------------------------------------------------------
def list_sample_files(sample_dir):
    """Image files placed directly inside sample_images/ (for quick demos)."""
    if not os.path.isdir(sample_dir):
        return []
    return sorted(f for f in os.listdir(sample_dir)
                  if f.lower().endswith(IMAGE_EXTS) and os.path.isfile(os.path.join(sample_dir, f)))




# ----------------------------------------------------------------------
# 4. STREAMLIT USER INTERFACE
# ----------------------------------------------------------------------
# Fixed processing settings. Only two can be changed (in "Result looks wrong?").
DEFAULT_PARAMS = {"max_side": 800, "blur": 5, "method": "auto", "flip": False, "min_area": 10, "max_dot_area": 300}


def to_png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def choose_image(key):
    """An upload box plus a list of examples. Returns (decoded image, original bytes) or (None, None)."""
    uploaded = st.file_uploader("Upload a Kolam image (PNG or JPG)", type=["png", "jpg", "jpeg"], key=f"upload_{key}")
    samples = list_sample_files(SAMPLE_DIR)
    choice = st.selectbox("Or try an example", ["(none)"] + samples, key=f"example_{key}") if samples else None
    try:
        original_bytes = None
        if uploaded is not None:
            original_bytes = uploaded.getvalue()
        elif choice and choice != "(none)":
            with open(os.path.join(SAMPLE_DIR, choice), "rb") as f:
                original_bytes = f.read()
        if original_bytes is None:
            return None, None
        return decode_image(original_bytes), original_bytes  # the original bytes are never changed
    except Exception as e:
        st.error(f"Could not load the image: {e}")
        return None, None


def reconstruction_tab():
    """Upload an image and compare original / processed / rebuilt."""
    st.write("Upload a photo or drawing of a Kolam. It is rebuilt as a clean black-and-white drawing.")
    img, original_bytes = choose_image("reconstruction")
    with st.expander("Result looks wrong? Adjust"):
        flip = st.checkbox("Swap light and dark", help="Tick this if the background was mistaken for the pattern.")
        max_dot = st.slider("Biggest dot size", 50, 1000, 300, help="Raise this if the dots are not found.")
        rebuild_mode = st.selectbox("Reconstruction mode", ["Faithful trace", "Cleaned trace", "Smooth redraw"],
            help="Faithful trace preserves extracted pixels; Smooth redraw simplifies contours for cleaner lines.")
        threshold_method = st.selectbox("Threshold", ["auto", "otsu", "adaptive"],
            help="Try adaptive for shadows; Otsu for clean images.")
        boost = st.checkbox("Enhance faint chalk lines (CLAHE)", value=False,
            help="Local contrast enhancement; useful for weak lines, but may amplify floor texture.")
    params = dict(DEFAULT_PARAMS, flip=flip, max_dot_area=max_dot, method=threshold_method,
                  enhance_contrast=boost)
    if img is None:
        st.info("Upload an image or pick an example to begin.")
        return
    try:
        analysis = analyze(img, params)
        mode_map = {"Faithful trace": "faithful", "Cleaned trace": "clean", "Smooth redraw": "auto"}
        rebuilt = reconstruct_kolam(analysis, params, method=mode_map[rebuild_mode])
    except ValueError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Something went wrong while processing this image: {e}")
        return

    with st.expander("Experimental Kolam type suggestion (four-class dataset)"):
        st.caption("Trained using one uploaded reference image each for Pulli, Sikku, Padi and Lotus. "
                   "Synthetic image augmentations are NOT independent training photographs. "
                   "The result is tentative, not a validated recognition system.")
        if st.button("Suggest Kolam type", key="prototype_suggest"):
            try:
                from prototype_classifier import load as load_four_type, predict as predict_four_type
                proposed = predict_four_type(load_four_type(), img)
                st.session_state["prototype_type_result"] = proposed
            except Exception as exc:
                st.error(f"Prototype classifier unavailable: {exc}")
        suggestion = st.session_state.get("prototype_type_result")
        if suggestion:
            st.info("Prototype suggestion: **" + suggestion["label"] + "**")
            st.caption(suggestion["note"] + f" Orientation agreement: {suggestion['agreement']:.0%} (not model accuracy).")

    c1, c2, c3 = st.columns(3)
    c1.image(original_bytes, output_format="PNG" if original_bytes[:8] == PNG_SIGNATURE else "auto",
             caption="Original (your upload, unchanged)")
    c2.image(255 - analysis["clean"], output_format="PNG", caption="Processed (black and white)")
    c3.image(rebuilt["image"], output_format="PNG", caption="Rebuilt (a clean drawing, an approximation)")
    (st.info if rebuilt["verdict"] == "close" else st.warning)(rebuilt["summary"])
    st.caption("The comparison measures similarity to the *processed mask*, not accuracy against the unknown original geometry.")
    for note in analysis["notes"]:
        st.warning(note)
    with st.expander("What this rebuild cannot do"):
        st.markdown("\n".join(f"- {text}" for text in rebuilt["limitations"]))
    st.download_button("Download the rebuilt drawing (PNG)", to_png_bytes(rebuilt["image"]),
                       file_name="kolam_rebuilt.png", mime="image/png")


def variations_section(gallery):
    """Make four new, validated versions of a generated or previously downloaded pattern."""
    st.divider()
    st.subheader("Pattern Variations")
    st.write("Choose one generated pattern, or upload a previously downloaded Kolam PNG with saved settings.")

    uploaded = st.file_uploader("Upload a previously generated Kolam PNG (optional)",
                                type=["png"], key="source_pattern_upload")
    source = None
    if uploaded is not None:
        data = uploaded.getvalue()
        settings = read_png_settings(data)
        if settings is None:
            st.warning("This PNG has no readable KOLAM GEN settings. Select a gallery pattern instead.")
        elif not png_matches_settings(data, settings):
            st.warning("This PNG does not match its saved settings. Select a gallery pattern instead.")
        else:
            source = settings
    if source is None and gallery.get("patterns"):
        patterns = gallery["patterns"]
        choice = st.selectbox("Select a source pattern", range(len(patterns)),
                              format_func=lambda i: f"Pattern {i + 1}",
                              key="variation_source")
        source = settings_of(patterns[choice])
    if source is None:
        st.info("Generate a pattern above, or upload a valid KOLAM GEN pattern PNG.")
        return

    signature = tuple(source[k] for k in ("grid_size", "style", "complexity", "symmetry", "seed"))
    if st.session_state.get("variation_signature") != signature:
        st.session_state.variation_signature = signature
        st.session_state.variation_round = 0
        st.session_state.pop("variation_result", None)

    left, right = st.columns(2)
    make = left.button("Generate 4 Variations", key="variation_generate")
    again = right.button("Generate Again", key="variation_again")
    if make or again:
        if again:
            st.session_state.variation_round += 1
        else:
            st.session_state.variation_round = 0
        try:
            st.session_state.variation_result = generate_variations(
                source, round_no=st.session_state.variation_round)
        except ValueError as exc:
            st.error(f"Could not generate variations: {exc}")
            st.session_state.pop("variation_result", None)

    result = st.session_state.get("variation_result")
    if result is None:
        return
    st.markdown("**Original pattern (unchanged)**")
    st.image(result["original"]["image"], channels="BGR", width=300)
    columns = st.columns(2)
    for i, item in enumerate(result["items"]):
        with columns[i % 2]:
            st.markdown(f"**{item['title']}**")
            st.caption(item["blurb"])
            if item["valid"]:
                st.image(item["image"], channels="BGR", use_container_width=True)
                st.caption(item["description"])
                st.download_button("Download " + item["title"],
                                   png_with_settings(to_png_bytes(item["image"]), item["settings"]),
                                   file_name=item["filename"], mime="image/png",
                                   key=f"variation_download_{i}_{st.session_state.variation_round}")
            else:
                st.warning(item["description"])


def sikku_tab():
    """Independent continuous-loop generator; other project features are untouched."""
    st.info("Sikku-inspired single-loop mode: one closed line around every grid dot. "
            "It prioritizes topology, so traditional symmetry options are not enforced here.")
    c1,c2,c3 = st.columns(3)
    size = c1.slider("Sikku dots per side",3,15,7,key="sikku_size")
    complexity = c2.slider("Sikku detail",1,5,3,key="sikku_complexity")
    style = c3.selectbox("Sikku structure",SIKKU_STYLES,key="sikku_style")
    if st.button("Generate Continuous-Loop Kolams",type="primary",key="sikku_generate"):
        try:
            gallery=generate_sikku_gallery(size,style,complexity,
                                           int(np.random.randint(0,100000)),4)
            st.session_state.sikku_gallery=gallery
        except (RuntimeError,ValueError) as e:
            st.error(f"Could not generate Sikku path: {e}")
    gallery=st.session_state.get("sikku_gallery")
    if not gallery:
        st.caption("Choose the settings above, then generate four Sikku-inspired designs.")
        return
    hq=True  # Automatically export smooth 2× PNG; no resolution option.
    cols=st.columns(2)
    for i,pattern in enumerate(gallery["patterns"]):
        with cols[i%2]:
            st.image(pattern["image"],channels="BGR",caption=f"Sikku {i+1} · {pattern['style']}")
            st.caption("One closed path; zero open ends; no structural crossings. "
                       f"Minimum dot clearance: {pattern['geometry']['clearance']:.2f} grid steps")
            img=(render_sikku(pattern['geometry'],scale=2) if hq else pattern['image'])
            st.download_button(f"Download Sikku {i+1}",to_png_bytes(img),
                               file_name=f"sikku_{pattern['seed']}{'_2x' if hq else ''}.png",
                               mime="image/png",key=f"sikku_dl_{i}_{pattern['seed']}_{int(hq)}")
    if gallery["note"]: st.warning(gallery["note"])


def authentic_kolam_tab():
    """New Kolam-specific closed-loop grammar with style-aware image rendering."""
    st.write("Generate original Sikku-inspired Kolam images from closed, dot-avoiding curves, "
             "rather than placing random geometric shapes.")
    col1,col2,col3=st.columns(3)
    n=col1.slider("Pulli dots per side",3,15,7,key="v5_grid")
    detail=col2.slider("Loop detail",1,5,4,key="v5_detail")
    render_style=col3.selectbox("Image appearance",RENDER_STYLES,key="v5_render")
    st.caption("A tile-based grammar creates closed loops. The solver merges loops until one "
               "continuous curve remains. These are Sikku-inspired designs; full traditional "
               "authenticity and mirror symmetry are not certified.")
    if st.button("Generate New Kolam Images",type="primary",key="v5_generate"):
        try:
            st.session_state.v5_gallery=generate_kolam_gallery(
                n=n,detail=detail,seed=int(np.random.randint(0,100000)),render_style=render_style)
        except Exception as exc:
            st.error(f"Kolam generation failed: {exc}")
    gallery=st.session_state.get("v5_gallery",[])
    if not gallery:
        st.info("Choose settings and click Generate New Kolam Images.")
        return
    scale=2  # Automatic high-quality export.
    cols=st.columns(2)
    for i,item in enumerate(gallery):
        with cols[i%2]:
            st.image(item['image'],channels="BGR",caption=f"Kolam {i+1}")
            v=item['validation']
            st.caption(f"Closed loops: {v['loops']} · Open ends: {v['open_ends']} · "
                       f"Minimum dot clearance: {v['min_clearance_grid']:.2f} grid units")
            png=render_kolam(item['geometry'],style=item['style'],scale=scale)
            st.download_button(f"Download Kolam {i+1} PNG",data=to_png_bytes(png),
                               file_name=f"sikku_kolam_{item['seed']}_{scale}x.png",mime="image/png",
                               key=f"v5_download_{i}_{item['seed']}_{scale}")


def traditional_kolam_tab():
    """Template-guided Kolam images with explicit dots and hand-authored path families."""
    st.write("Kolam-specific template families: dot weaving, lotus pulli and padi enclosure. "
             "These are newly rendered, seed-variable designs, not random motif scatter.")
    c1,c2,c3=st.columns(3)
    family=c1.selectbox("Kolam family",TRADITIONAL_FAMILIES,key="traditional_family")
    grid=c2.slider("Pulli grid size",3,15,7,key="traditional_grid")
    detail=c3.slider("Detail",1,5,3,key="traditional_detail")
    appearance=st.selectbox("Image rendering",TRADITIONAL_APPEARANCES,key="traditional_appearance")
    st.caption("Sikku Dot Weave uses diamond rows of dots and closed eye-loops; Pulli Lotus uses "
               "dot-guided floral geometry; Padi uses stepped square enclosures. "
               "These are traditional-style template designs, not authenticated reproductions of a specific Kolam.")
    if st.button("Generate Kolam Images",type="primary",key="traditional_generate"):
        seed=int(np.random.randint(0,1_000_000))
        try:
            st.session_state['traditional_gallery']=[generate_traditional_kolam(
                family=family,grid=grid,detail=detail,seed=seed+i,
                style=appearance,scale=1) for i in range(4)]
            st.session_state['traditional_source']=(family,grid,detail,appearance)
        except Exception as exc:
            st.error(f"Generation failed: {exc}")
            return
    gallery=st.session_state.get('traditional_gallery',[])
    if gallery:
        for item in gallery:
            hidden = item.get('requested_dots', 0) - item.get('visible_dots', 0)
            if hidden:
                st.warning(f"{item['family']}: {hidden} intended dot(s) were too close to generated curves. "
                           "This output is not a fully verified pulli arrangement; try another seed or reference-guided mode.")

    if gallery:
        st.caption("Output consists of new images built from explicit Kolam vector paths, not image filters.")
        quality=2  # Automatic 2× export.
        cols=st.columns(2)
        for i,item in enumerate(gallery):
            with cols[i%2]:
                st.image(item['image'],channels='BGR',caption=f"{item['family']}")
                st.caption(f"Visible pulli dots: {item['visible_dots']} · Closed paths: {len(item['paths'])}")
                if quality==1:
                    image=item['image']
                else:
                    image=generate_traditional_kolam(family=item['family'],grid=item['grid'],
                        detail=item['detail'],seed=item['seed'],style=item['style'],scale=quality)['image']
                st.download_button("Download Kolam PNG",to_png_bytes(image),
                    file_name=f"kolam_{item['family'].lower().replace(' ','_')}_{item['seed']}_{quality}x.png",
                    mime='image/png',key=f"traditional_dl_{i}_{item['seed']}_{quality}")


def reference_kolam_tab():
    """Generate high fidelity visual versions of a user-provided real Kolam."""
    st.write("Upload a clear photograph of a real Kolam. This mode traces the actual linework "
             "and creates geometry-preserving rotated or reflected versions. It does not invent a new traditional design.")
    upload=st.file_uploader("Reference Kolam photo",type=["png","jpg","jpeg"],key="reference_kolam_upload")
    if upload is None:
        st.info("Upload a traditional Kolam image to preserve its real structure.")
        return
    method=st.selectbox("Extract lines",["auto","otsu","adaptive"],key="reference_threshold")
    invert=st.checkbox("Invert foreground",key="reference_invert")
    style=st.selectbox("Rendering",["Rice flour on dark stone","Clean white lines","Festive colour"],key="reference_style")
    try:
        img=decode_image(upload.getvalue())
        mask=extract_reference_ink(img,method=method,invert=invert)
        st.image(255-mask,caption="Extracted Kolam structure (black lines = detected ink)",clamp=True)
        for i,(label,layout) in enumerate(reference_variants(mask)):
            if i%2==0:
                cols=st.columns(2)
            result=render_reference(layout,style,seed=i)
            with cols[i%2]:
                st.image(result,channels="BGR",caption=label)
                st.download_button(f"Download {label}",to_png_bytes(result),
                    file_name=f"reference_kolam_{i}.png",mime="image/png",key=f"ref_dl_{i}")
    except Exception as exc:
        st.error(f"Could not trace reference: {exc}")


def template_guided_kolam_tab():
    """Validated, fixed-template generation rather than random motif placement."""
    st.write("Choose a Kolam family to generate a design from an explicit dot-and-curve template. "
             "These templates are Kolam-inspired and have not been independently certified as traditional examples.")
    a,b=st.columns(2)
    family=a.selectbox("Template family",["sikku","pulli","padi"],key="tpl_family")
    appearance=b.selectbox("Image appearance",TEMPLATE_STYLES,key="tpl_appearance")
    size=1024  # Automatic export size.
    seed=None  # Fresh internal seed for each click.
    if st.button("Generate Template-Guided Kolam",type="primary",key="tpl_generate"):
        try:
            st.session_state['tpl_result']=generate_template_kolam(
                family=family,seed=int(np.random.default_rng().integers(0, 2_000_000_000)),style=appearance,size=size)
            st.session_state['tpl_result_for']=(family,appearance)
        except Exception as exc:
            st.session_state.pop('tpl_result',None)
            st.error(f"Unable to generate a valid Kolam: {exc}")
    item=st.session_state.get('tpl_result') if st.session_state.get('tpl_result_for') == (family,appearance) else None
    if item:
        st.image(item['image'],channels='BGR',caption=item['name'])
        report=item['validation']
        st.caption(f"Validated closed paths: {report['closed_paths']} · Dots: {report['dots']} · "
                   f"Minimum line-to-dot distance: {report['minimum_dot_clearance']:.3f} grid units")
        st.download_button("Download Kolam PNG",to_png_bytes(item['image']),
                           file_name=f"template_kolam_{item['family']}_{item['seed']}.png",
                           mime="image/png",key="tpl_dl")


def seven_reference_styles_tab():
    """Generate procedural compositions informed by the seven supplied references."""
    st.write("Choose a Kolam family. The app automatically chooses a fresh variation and renders a high-quality image. "
             "Designs are procedural, inspired by your references; the separately trained four-class prototype classifies but does not generate them.")
    a, b, c = st.columns(3)
    style = a.selectbox("Kolam / Rangoli family", SEVEN_STYLES, key="seven_family")
    appearance = b.selectbox("Rendering", SEVEN_APPEARANCES, key="seven_appearance")
    detail = c.slider("Detail", 1, 5, 3, key="seven_detail")
    size = 1024  # Automatic high-quality output size.
    with st.expander("Show original reference for this family"):
        example = seven_reference_image(style)
        if example is not None:
            st.image(example, channels="BGR", caption="Your uploaded reference — not a generated result")
    if st.button("Generate Kolam / Rangoli Image", type="primary", key="seven_generate"):
        try:
            st.session_state['seven_result'] = generate_seven_style(
                style, seed=int(np.random.default_rng().integers(0, 2_000_000_000)), detail=detail, appearance=appearance, size=size)
            st.session_state['seven_result_for']=(style,appearance,detail)
        except Exception as exc:
            st.session_state.pop('seven_result', None)
            st.error(f"Generation failed: {exc}")
    result = (st.session_state.get('seven_result') if st.session_state.get('seven_result_for') == (style,appearance,detail) else None)
    if result:
        st.image(result['image'], channels="BGR", caption=result['style'])
        st.caption(result['note'])
        st.download_button("Download Generated PNG", to_png_bytes(result['image']),
                           file_name="kolam_"+str(result['style']).lower().replace(' ', '_')+".png",
                           mime="image/png", key="seven_download")


def create_tab():
    """Minimal generation experience: type, complexity, generate and download."""
    from simple_generator import TYPE_OPTIONS, COMPLEXITY_OPTIONS, generate_for_user

    st.subheader("Generate a Kolam")
    left, right = st.columns(2)
    with left:
        kolam_type = st.selectbox("Kolam Type", TYPE_OPTIONS, key="simple_kolam_type")
    with right:
        complexity = st.selectbox("Complexity", COMPLEXITY_OPTIONS,
                                  index=1, key="simple_complexity")
    current_selection = (kolam_type, complexity)

    if st.button("Generate Kolam", type="primary", use_container_width=True):
        try:
            with st.spinner("Generating your Kolam..."):
                output = generate_for_user(kolam_type, complexity)
            st.session_state["simple_kolam_output"] = output
            st.session_state["drawing_tutorial_step"] = 0
            st.session_state.pop("drawing_tutorial_cache", None)
        except Exception as exc:
            st.session_state.pop("simple_kolam_output", None)
            st.error(f"Unable to generate Kolam: {exc}")

    output = st.session_state.get("simple_kolam_output")
    if output and (output["type"], output["complexity"]) == current_selection:
        st.image(output["image"], channels="BGR",
                 caption=f"{kolam_type} Kolam — {complexity}", use_container_width=True)
        st.download_button("Download Kolam PNG", data=to_png_bytes(output["image"]),
                           file_name=f"kolam_{kolam_type.lower().replace(' ', '_')}_{complexity.lower()}.png",
                           mime="image/png", use_container_width=True)
        st.caption(output["note"])

        # Built-in learn-to-draw guide; no additional generation settings.
        from drawing_tutorial import build_tutorial
        if "drawing_tutorial_cache" not in st.session_state:
            st.session_state["drawing_tutorial_cache"] = build_tutorial(
                output["image"], kolam_type)
        guide = st.session_state["drawing_tutorial_cache"]
        total = len(guide["frames"])
        step = max(0, min(st.session_state.get("drawing_tutorial_step", 0), total - 1))
        st.divider()
        st.subheader("Learn to Draw")
        st.caption(guide["notice"])
        st.progress((step + 1) / total, text=f"Step {step + 1} of {total}")
        st.image(guide["frames"][step], channels="BGR",
                 caption=f"Drawing guide — Step {step + 1}", use_container_width=True)
        st.markdown(f"**Step {step + 1}:** {guide['instructions'][step]}")
        prev_col, next_col = st.columns(2)
        with prev_col:
            if st.button("← Previous Step", disabled=step == 0,
                         use_container_width=True, key="drawing_prev"):
                st.session_state["drawing_tutorial_step"] = step - 1
                st.rerun()
        with next_col:
            if st.button("Start Again" if step == total - 1 else "Next Step →",
                         use_container_width=True, key="drawing_next"):
                st.session_state["drawing_tutorial_step"] = 0 if step == total - 1 else step + 1
                st.rerun()

        # Automatic educational card below the completed drawing tutorial.
        # No extra input required: content follows the generated Kolam type.
        from kolam_education import get_kolam_fact
        knowledge = get_kolam_fact(output["type"])
        st.divider()
        st.subheader("Learn About This Kolam")
        st.markdown(f"**{knowledge.name}**")
        st.write(knowledge.overview)
        st.markdown("**Cultural background**")
        st.write(knowledge.cultural_note)
        st.markdown("**Did you know?**")
        st.write(knowledge.fun_fact)
        st.caption("A brief cultural note about the selected Kolam family; individual designs and regional practices may vary.")
        st.markdown("**Further reading:** " + " · ".join(
            f"[{label}]({url})" for label, url in knowledge.sources))


def main():
    st.set_page_config(page_title="KOLAM GEN", page_icon="🪔", layout="wide")
    st.title("🪔 KOLAM GEN")
    st.caption("Reconstruct Kolam images or generate reference-derived Kolams. Choose only the Kolam type and complexity.")
    tabs = st.tabs(["Reconstruction", "Generate New Kolam"])
    with tabs[0]:
        reconstruction_tab()
    with tabs[1]:
        create_tab()


if __name__ == "__main__":
    main()
