**Latest prototype update:** the Padi Kolam dataset has been expanded with 12 additional user-provided images. The classifier and learned structure bank were retrained on the updated dataset. See `PADI_INCREMENTAL_TRAINING_NOTES.md`.

# KOLAM GEN

**Latest prototype update:** the Pulli Kolam dataset has been expanded with 12 additional user-provided images. The classifier and learned structure bank were retrained on the updated dataset. See `PULLI_INCREMENTAL_TRAINING_NOTES.md`.

# KOLAM GEN V11

**New: Template-guided Kolam Images** is the default generation mode. It uses three explicit dot/path starter templates and geometry-preserving variations with a vectorized path-closure and dot-clearance validator. See `V11_TEMPLATE_GUIDE.md` for limitations.

# KOLAM GEN V8 — higher-fidelity reconstruction and reference-guided output

**New:** Reconstruction now offers **Faithful trace** (pixel-preserving) and **Smooth redraw**, plus explicit Otsu/adaptive threshold controls. Generate New Kolam includes **Reference-guided Kolam Images**, which traces a supplied real Kolam and produces geometry-preserving rotations/mirrors in three render styles. This is the recommended path to get output based on a real Kolam rather than artificial motifs. See `V8_CHANGELOG.md` for claims, tests and limitations.

# KOLAM GEN V7 — Efficient Kolam Generator

V7 optimizes the existing V6 template-guided generator. It retains Sikku Dot Weave, Pulli Lotus and Padi Kolam families, and all other previous modules and Streamlit controls.

## Run on Windows

```powershell
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
.\venv\Scripts\python -m streamlit run app.py
```

Open http://localhost:8501, then Generate New Kolam → Traditional-style Kolam Images.

## Algorithm changes

- Reduce over-dense sample points in Sikku Dot Weave from `max(50,95*count)` to `max(48,28*count)`; the image is still rendered with OpenCV anti-aliasing.
- Stream squared distance checks per path and use only 2D broadcast arrays, avoiding a large 3D dot×stroke-point tensor.
- Calculate dot clearance once and reuse it.
- Cache structural geometry by family/grid/detail/seed; reuse it across render styles and export resolutions.
- Batch draw multiple polylines with OpenCV, and reuse calculated pixel coordinates.

## Validation

Run `python test_optimized.py` to test 315 configurations and deterministic 2× exports. Run `python test_traditional.py` for the pre-existing tests.

**Important:** This implementation makes Kolam-inspired images following three explicit templates. It does not certify cultural authenticity or guarantee a single stroke for every family.

See `BENCHMARKS_V7.md` for measured timings and limitations.

# KOLAM GEN V6 — Template-guided Kolam Images

## Run (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
.\venv\Scripts\python -m streamlit run app.py
```
Open http://localhost:8501 and select **Generate New Kolam → Traditional-style Kolam Images**.

Choose **Sikku Dot Weave**, **Pulli Lotus**, or **Padi Kolam**, grid size, detail and image appearance, then click **Generate Kolam Images**. Download 1×, 2×, or 3× PNG files.

The older generator modes, Reconstruction, and Pattern Variations remain available. The Recognition tab and Random Forest training have been removed.

## Code files
- `traditional_kolam.py`: NEW template-guided Kolam geometry, geometric validity checks and image rendering.
- `app.py`: Updated Streamlit application with Traditional-style Kolam Images as the default generation mode.
- `kolam_grammar.py`, `kolam_generator.py`, `kolam_validator.py`, `kolam_renderer.py`: Previous V5 Sikku grammar engine.
- `sikku_engine.py`: Previous spanning-tree-based Sikku-inspired generator.
- `generation.py`, `variations.py`: Geometric pattern generation and its four variations.
- `feature_extraction.py`, `reconstruction.py`: Image analysis and reconstruction.
- `test_traditional.py`: Automated tests.

## Implementation truthfulness
These are mathematically generated new Kolam-style images using **three explicitly designed families**, not image-to-image model output or a generative-AI dataset. The Sikku Dot Weave family positions dots within eye-loop lobes. The Padi family draws tiered square enclosures and a central flower. The Pulli Lotus family draws dot-guided floral paths. Closed-path and dot-clearance checks are performed. This does **not** verify traditional authenticity, cultural provenance, or the single-continuous-loop condition for every family. For exact replication of a named traditional Kolam, provide a verified reference template (a photo or traced vector path) and use it as the template instead of claiming these are exact historical designs.

## Automated test
```powershell
.\venv\Scripts\python test_traditional.py
```

## Two-tab interface
The app has **Reconstruction** and **Generate New Kolam** only. Recognition functionality and its scikit-learn dependency were removed from this edition. Image feature extraction remains because reconstruction uses it.


## V10 efficiency improvements

See `V10_OPTIMIZATION_NOTES.md` for measured timings, test results and limitations. Run with `python -m streamlit run app.py`. Recognition remains removed.

## V12: Seven user-reference-inspired styles

A new default mode in the Generate New Kolam tab supports Sikku dot weave, Peacock floral, Circular ornamental, Interwoven floral, Hexagon and star, Floral rangoli, and Lotus floral. The seven reference photos are in `reference_examples/`. Generation is procedural and deterministic by seed; **no image-generation model has been trained on these seven examples**. See `V12_SEVEN_STYLES_GUIDE.md`.
