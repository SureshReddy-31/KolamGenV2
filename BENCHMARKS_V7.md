# V7 optimization and measured results

## Methods

Using Python 3 with OpenCV and NumPy, each timing is the average of 10 calls to `generate()` using an 11×11 grid, detail level 5, consecutive unique seeds, after two warm-up calls. Comparison used the same environment with the original V6 `traditional_kolam.py`. Timings may vary across computers and runs.

| Family | Scale | V6 seconds | V7 seconds | Result |
|---|---:|---:|---:|---|
| Sikku Dot Weave | 1× | 0.09090 | 0.02888 | ~3.15× faster |
| Sikku Dot Weave | 2× | 0.14536 | 0.05465 | ~2.66× faster |
| Pulli Lotus | 1× | 0.01774 | 0.01422 | ~1.25× faster |
| Pulli Lotus | 2× | 0.03768 | 0.04117 | Slightly slower |
| Padi Kolam | 1× | 0.01591 | 0.01514 | Similar |
| Padi Kolam | 2× | 0.03794 | 0.04544 | Slower |

The largest speedup is in Sikku Dot Weave, which previously oversampled every row. Faster sampling reduces intermediate geometry and distance-check work. For simpler families, drawing/texture allocation dominates, so V7 may be slightly slower for 2× outputs. **No blanket speedup or visual-quality improvement is claimed.**

## Automated tests

- 315 combinations of family × grid × detail × seed passed `test_optimized.py`.
- Repeated renders for each of the 3 families × 3 styles at 2× resolution were byte-for-byte identical for identical settings.
- Existing `test_traditional.py` passed 72 combinations.
- Validation checks remain the same closure and dot-centre clearance checks present in V6. These checks do not establish complete traditional Kolam correctness.

## Important limitations

- Dot clearance uses distances from sampled curve points to dots, not exact analytic Bézier-to-dot distances.
- Some decorative paths are separate closed loops; not all outputs have a single global stroke.
- Realism and traditional visual authenticity have not been independently evaluated by expert Kolam artists or a user study.
