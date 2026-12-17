# RGB and grayscale polygon tracking: test runs and stability

## Overview

`torch_modular_tracking` fits a shared motion to samples inside a convex hull. The refreshed CPU study compares four Lucas–Kanade (LK) updates and ESM on a color octagon, then tests motion-specific presets and two-stage trackers on `book3` and `box`. **All 72 runs completed, covering 16,312 updates.** On the current octagon, forward LK oscillates during dimming; inverse LK drifts under occlusion but recovers by the final frame.

**Measurement basis:** the tables below use the `6bcd5e6` presets and bundled `polygon.mp4` (SHA-256 prefix `0c7f2ed3c6ad5f1f`). The [archived CSV](../benchmarks/polygon_results.csv) predates the video and preset refresh. The separate [CPU/GPU comparison](2026-12-16-233553-port-design-and-performance.md#adaptive-video-tracking) used the same current inputs for selected ESM/NCC cases; timings vary between runs.

## Relevant Files

Paths are relative to the repository root. Start with the results and runner.

- [Historical summary](../benchmarks/polygon_results.csv) — one row per sequence, method, color mode and precision. For a new run the CLI writes `summary.csv` and `frames.csv` under `--output`. The latter includes vertices, steps, time and errors. Files under `runs/` are local artifacts.
- [benchmarks/polygons.py](../benchmarks/polygons.py) — `REGIONS` gives the exact initial polygons, `cases()` the chosen presets/overrides, `images()` the frame order, `landmarks()` the scoring points and `trial()` the tracking loop. [Manual marks](../benchmarks/polygon_landmarks.csv) are independent visual estimates on [book3](../data/0_Easy/book3/) and [box](../data/0_Easy/box/).
- [Color stress video](../examples/polygon.mp4) and [renderer](../examples/make_polygon_stress.py) — `OCTAGON`, `motion(i)` and `frames()` define the geometry and disturbances. The benchmark still calls this sequence `stress`.
- [Presets and paper references](../README.md#start-with-a-tested-preset) — [FALK](../configs/falk_homography.yaml), [IALK](../configs/ialk_homography.yaml), [FCLK](../configs/fclk_homography.yaml), [ICLK](../configs/iclk_homography.yaml), [ESM](../configs/esm_homography.yaml), [affine](../configs/iclk_affine.yaml), [book3](../configs/esm_ncc_ist.yaml), [default](../configs/default.yaml) and [translation](../configs/translational_2d.yaml).
- [demo.py](../demo.py) — `track()` initializes once and calls `update()`. [utils/opencv.py](../torch_modular_tracking/utils/opencv.py) handles BGR conversion, selection, playback and MP4 output.
- [Tracker](../torch_modular_tracking/tracker.py) — `forward()` evaluates a candidate; `update()` commits it. [Solver.forward](../torch_modular_tracking/solvers/base.py) applies bounds and RMS stopping checks. [ESM.step](../torch_modular_tracking/solvers/esm.py) selects the direct or [exponential homography increment](../torch_modular_tracking/warps/homography.py). [Solver implementations](../torch_modular_tracking/solvers/) contain the four LK `step()` methods.
- [Sequence regressions](../tests/test_polygon_sequences.py), [one-step ESM check](../tests/test_config.py), [warp derivatives and composition](../tests/test_components.py) and [existing polygon/normalization checks](../tests/test_polygons.py).
- [MTF core design, §6](2026-12-15-175214-mtf-core-design.md) explains the C++ LK directions and ESM curvature. [Tracking math](2026-12-16-162028-readable-tracking-math.md) covers the port's update equations and centering.

## Detailed Explanation

### Run the current checks

Run from the repository root with `python -m pip install -e ".[demo,test]"` if needed. The CPU rerun used PyTorch 2.14.0, one PyTorch thread and one OpenCV thread on a Ryzen 9 9950X pinned to logical CPU 6. Each case tracks one continuous trajectory. The 18 configurations (8 octagon, 5 book, 5 box) each ran in grayscale and RGB at two public precisions. Homography fitting uses float64 internally in both modes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_polygon_sequences.py tests/test_polygons.py::test_polygon_video
python -m benchmarks.polygons --sequence stress --double --output runs/octagon-study
# With the optional box JPEGs installed:
python -m benchmarks.polygons --sequence box --double --output runs/box-study
```

`--double` adds float64 controls to float32. In the archived CSV, `falk`/`ialk`/`fclk`/`iclk`/`esm` correspond to today's `*_homography` presets, `affine` to `iclk_affine`, `polygon` to `default`, and `book3` to `esm_ncc_ist`. `python examples/make_polygon_stress.py` regenerates the octagon if missing. Use the supplied MP4 for direct comparisons because encoding can affect the results.

**`book3` runner caveat:** `cases("book3")` still requests the obsolete `falk_translation` preset, so an unfiltered CLI run stops there. The hand-marked regression above loads `esm_ncc_ist` directly. To compare all five book cases with the installed presets, use `trial` directly:

```python
import cv2, torch
from benchmarks import polygons as b
from torch_modular_tracking.utils import load_config
from torch_modular_tracking.utils.opencv import tracking_frame

cv2.setNumThreads(1)
torch.set_num_threads(1)
translation = load_config("configs/translational_2d.yaml")
ic = load_config("configs/iclk_homography.yaml") | {"warp": "ist"}
esm = load_config("configs/esm_ncc_ist.yaml")
sim = esm | {"warp": "similitude"}
marks = b.landmarks("book3")
for rgb in (False, True):
    frames = [tracking_frame(im, rgb) for im in b.images("book3")]
    for label, cfg, coarse in [("translation", translation, None), ("iclk-ist", ic, None),
                               ("book3", esm, None), ("esm-sim", sim, None),
                               ("iclk-ist+esm-sim", sim, ic)]:
        for dtype in (torch.float32, torch.float64):
            rows, failure = b.trial(frames, b.REGIONS["book3"], marks, cfg, coarse, dtype=dtype)
            print(label, rgb, dtype, b.summarize(rows, failure))
```

**Scoring:** all reported frames are one-based. The renderer's `i` starts at zero. Frame 1 initializes a fixed template and is excluded. RMS is the square root of the mean squared Euclidean point error over scored frames and points. `worst_px` is a single point, `last_rms_px` a single frame. Timing covers successful updates including coarse preprocessing, excluding file decoding, initial BGR conversion, initialization, scoring and display. `at_limit` means either stage used its entire iteration budget; it does not establish nonconvergence by itself.

### Color octagon: matched motion, then stress

The 192-frame video has independently moving clutter and a closed motion path. Frames 1–48 are affine, 49–96 introduce perspective, 97–144 dim to 60% intensity and back, 145–192 sweep an opaque bar across the target. OpenCV projects the eight initial vertices with the analytic transform on every frame. The tracker only receives the first polygon and decoded images.

The four LK presets use SSD and an eight-parameter homography, with forward/inverse and additive/compositional variants. The Benhimane–Malis ESM preset uses SSD and the mean of current and template Jacobians. Its `exponential: true` option right-composes `exp(A − tr(A) I / 3)`; subtracting the trace changes only projective scale. All five use a 50×50 bounding grid, 30 iterations and 0.01 px RMS sample tolerance. The demo's ESM/NCC uses a direct increment, 60×60 and 20 iterations. `esm-ncc` changes only the appearance in the paper preset, isolating the effect of normalization.

Refreshed float32 results, **grayscale / RGB**. RMS and peak errors in pixels:

| Case | Whole clip RMS | Dimming RMS | Peak individual error | Frames at limit |
|---|---:|---:|---:|---:|
| FALK | 0.4099 / 0.3957 | 0.609 / 0.587 | 3.49 / 3.29 | 20 / 21 |
| FCLK | 0.4099 / 0.3957 | 0.609 / 0.587 | 3.49 / 3.29 | 20 / 21 |
| IALK | 1.3241 / 1.2973 | 1.274 / 1.264 | 17.74 / 17.36 | 3 / 3 |
| ICLK | 1.3239 / 1.2973 | 1.274 / 1.264 | 17.74 / 17.36 | 3 / 3 |
| ESM, SSD, exponential | 0.7940 / 0.7549 | 0.742 / 0.734 | 11.43 / 10.29 | 2 / 2 |
| `esm-ncc`, exponential | 0.4105 / 0.4024 | 0.121 / 0.122 | 4.57 / 4.39 | 0 / 0 |
| `default`, ESM/NCC | 0.3956 / 0.3888 | 0.091 / 0.088 | 4.54 / 4.22 | 0 / 0 |
| `iclk_affine`, SSD | 100.2708 / 97.7749 | 75.983 / 72.221 | 301.26 / 296.64 | 72 / 60 |

- **Geometry:** before dimming, all homography presets stayed below 0.23 px at every vertex. Affine stayed below 0.08 px in the matched first phase, then crossed 10 px frame RMS at frame 58 in grayscale and 59 in RGB. Its later errors include model mismatch.
- **Oscillation:** grayscale FALK and FCLK hit the 30-step cap on frames 111–130. Replaying frame 121 with 60 single steps, FALK moved 1.367 px RMS from step 59 to 60 but only 0.000044 px from 58 to 60. That is a two-cycle. With exponential ESM, switching only SSD to NCC reduced grayscale dimming RMS from 0.742 to 0.121 px.
- **Drift and recovery:** both inverse LK variants exceeded 10 px frame RMS on frame 164, yet finished below 0.021 px frame RMS in both modes. The default ESM/NCC preset had a smaller transient peak and final RMS of 0.020 px grayscale / 0.023 px RGB. In the archived study, inverse LK ended above 100 px RMS. The old outcome is not reproducible on this input with these presets; the two runs do not isolate the cause.
- **Regression gates:** the tests require <0.5 px for the matched phases, <0.5 px for the demo through dimming, <10 px throughout the occlusion and <0.5 px at the end. A separate 8-bit color-only target has constant grayscale luminance 128, so NCC rejects grayscale while RGB must recover the shift within 0.05 px per coordinate.

### Real sequences and simple cascades

The 311 `book3` and 201 `box` JPEGs are all **single-channel**. The RGB path here tests identical-channel consistency. On `book3`, the tracking pentagon avoids the hand; score the four cover corners at six later frames. On `box`, track an inset hexagon and score four landmarks at eight later frames: the left end and cross of the top divider and the lower printed A and S. The lower silhouette initially used in a pilot changes relative to the print, producing a spurious ~75 px discrepancy at frame 101. The corrected marks stay on the printed face. These are approximate hand labels; small differences are below plausible marking error and the unmarked frames have no accuracy labels.

`+` denotes ICLK/SSD on `pyrDown` frames followed by full-resolution ESM/NCC. The coarse tracker carries its own prior. Lift its matrix with `S H S⁻¹`, `S = diag(2,2,1)`, and pass that guess to the fine tracker's functional `forward`. No future landmarks or resets enter either stage.

Grayscale float32 CPU results from the same sweep:

| Sequence | Method | Landmark RMS (px) | Median / p95 (ms) |
|---|---|---:|---:|
| book3 | FALK translation, mismatch control | 47.80 | 1.54 / 4.96 |
| book3 | ICLK isotropic scale + translation (IST) | 5.70 | 0.38 / 0.61 |
| book3 | ESM/NCC IST | 5.99 | 1.21 / 1.94 |
| book3 | ESM/NCC similitude | 4.34 | 1.71 / 1.88 |
| book3 | ICLK IST + ESM similitude | 4.34 | 2.28 / 3.10 |
| box | ICLK affine | 3.30 | 0.74 / 1.92 |
| box | ICLK homography | 2.61 | 0.80 / 2.58 |
| box | Paper ESM homography | 2.62 | 2.47 / 5.89 |
| box | Demo ESM/NCC homography | 2.66 | 2.98 / 7.10 |
| box | ICLK + demo homography | 2.66 | 2.46 / 3.50 |

Use IST for a cheap scale-aware book baseline; allowing rotation helped here. Use a homography for the box. The cascade reduced box p95 in this run with negligible measured accuracy change; the book cascade added cost. The regression thresholds are 8 px RMS for `book3` ESM/IST and 5 px for `box` demo ESM. Timings are descriptive, from one machine.

**Boundary control:** start `box` instead with `[(161,117),(407,110),(425,166),(430,427),(377,448),(176,448),(160,252)]`. Both ICLK and demo ESM raised `TrackingError` on frame 64 as samples left the image. The last valid pose was preserved exactly. This differs from in-bounds drift.

### Numerical assessment and demo

Of 16,312 updates, **564 reached a stage limit**: 460 on the octagon, 96 on `book3` (all translation controls) and 8 on `box`. To compare precision, reshape each trace's `vertices` to `(V,2)` and take the Euclidean distance per vertex on corresponding frames. Float32–float64 gaps stayed below 0.0004 px for octagon homographies and 0.00025 px on `box`. The largest octagon gap, 0.02004 px, was on the mismatched RGB affine case. The large tracking errors persisted in double precision.

The current demo uses the octagon automatically. With GUI-enabled OpenCV, `python demo.py --select --rgb` accepts points in any order. Two unpadded points expand to a rectangle; one point needs positive padding. See the [selection handoff](2026-12-16-170648-padded-polygon-tracking.md) for the controls. For a headless annotated run:

```sh
python demo.py --rgb --output runs/octagon-study/stress-rgb.mp4
```

## How to Investigate Beyond This Document

To distinguish oscillation from drift, replay the same frame from its normal previous pose. Run this in Python from the root; change `("falk_homography", 121)` to `("iclk_homography", 164)` for the occlusion case. On a different clip, choose a frame from `frames.csv` with a high step count or high `rms_px`.

```python
import torch
from benchmarks.polygons import REGIONS, cases, images, landmarks
from torch_modular_tracking import Tracker
from torch_modular_tracking.utils.opencv import tracking_frame

torch.set_num_threads(1)
label, n = "falk_homography", 121
cfg = next(cfg for name, cfg, _ in cases("stress") if name == label)
tracker = Tracker(**cfg)
frames = (tracking_frame(im, False) for im in images("stress"))
tracker.initialize(next(frames), REGIONS["stress"])
for _ in range(n - 2):
    tracker.update(next(frames))
frame = next(frames)
target = torch.tensor(landmarks("stress")[n])
tracker.solver.max_iters = 1
def sites():
    return tracker.warp(tracker.points, tracker.state)
def rms(v):
    return v.square().sum(1).mean().sqrt().item()
history = [sites()]
for k in range(1, 61):
    vertices = tracker.update(frame)
    history.append(sites())
    if k in (29, 30, 59, 60):
        print(k, rms(history[-1]-history[-2]), rms(history[-1]-history[-3]), rms(vertices-target))
```

The three distances are one-step sample motion, two-step sample motion and true vertex error. A small two-step distance alongside a large one-step distance suggests oscillation. On frame 164, grayscale ICLK vertex RMS **increased** from 10.01 px at step 30 to 11.53 px at step 60. More iterations on a single occluded frame did not improve the fit. [LMES](../torch_modular_tracking/solvers/lmes.py) offers damped ESM with trial acceptance; neither sweep measured it.

The [separate device comparison](2026-12-16-233553-port-design-and-performance.md#adaptive-video-tracking) found CPU/GPU coordinate differences below 0.00002 px on scored frames for the selected ESM/NCC cases. It did not compare the full solver sweep or native C++ polygon trajectories.
