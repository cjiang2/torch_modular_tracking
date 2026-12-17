# Polygon tracking: free points, padded hulls and a single demo

## Overview

`torch_modular_tracking` is a PyTorch implementation of direct image alignment: it estimates one geometric transformation from a fixed grayscale or RGB template and applies it to the user's reference coordinates. The completed change lets users select points in any order, including a single point with padding, through the existing `Tracker.initialize` API. It also consolidates the demo and moves polygon geometry and optional OpenCV helpers into reusable modules. This is a handoff for the implemented behavior, not a pending implementation plan.

## Relevant Files

Paths are relative to the repository root. Start with the first three files.

- [`torch_modular_tracking/ops/polygons.py`](../torch_modular_tracking/ops/polygons.py) — `convex_hull`, `prepare_region`, `masked_grid`, `inside_polygon` and `is_convex`. All selection rules and grid geometry live here.
- [`torch_modular_tracking/tracker.py`](../torch_modular_tracking/tracker.py) — `Tracker.initialize`, `points`, `region`, `forward` and `update`. Follow the distinction between the coordinates to return and the pixels used to fit the motion.
- [`demo.py`](../demo.py) — the single demo entry point. `track` shows the first-frame initialization and subsequent updates; `main` and `parse_args` handle the video and CLI.
- [`torch_modular_tracking/ops/sampling.py`](../torch_modular_tracking/ops/sampling.py) — `in_frame`, `sample` and `sample_with_gradient` operate on pixel coordinates independently of their source. [`solvers/base.py`](../torch_modular_tracking/solvers/base.py) consumes the fixed sample list, checks rank and bounds, and measures convergence over the samples.
- [`torch_modular_tracking/utils/opencv.py`](../torch_modular_tracking/utils/opencv.py) — `open_video`, `tracking_frame`, `select_points`, `draw_selection`, `play` and `can_display`. OpenCV is an optional demo dependency in [`pyproject.toml`](../pyproject.toml).
- [`examples/make_polygon_stress.py`](../examples/make_polygon_stress.py) renders the [192-frame octagon](../examples/polygon.mp4). `OCTAGON` gives the initial vertices and `motion(i)` maps frame-zero pixels to frame `i`. [Default preset](../configs/default.yaml): ESM/NCC with a direct homography increment.
- [`tests/test_tracker.py`](../tests/test_tracker.py) — padding validation, rectangle versus two landmarks, point and segment motion. [`tests/test_polygons.py`](../tests/test_polygons.py) — hull membership, output order, clipping, analytic warps and video normalization. [`tests/test_polygon_sequences.py`](../tests/test_polygon_sequences.py) — padded landmarks on the octagon, occlusion and real sequences. [`tests/test_geometry.py`](../tests/test_geometry.py) — degenerate inputs, borders and centering.
- [`README.md`](../README.md) — API and selection examples. [`benchmarks/polygons.py`](../benchmarks/polygons.py) and the [benchmark instructions](../benchmarks/README.md) cover sequence evaluation.

## Detailed Explanation

### One selection API

The old interface required an ordered convex outline or two opposite rectangle corners. It now accepts **one or more `(x, y)` pixel-center rows** on the processed first frame. Frames are `(1, H, W)` or `(3, H, W)` tensors. `padding` is a finite, nonnegative radius in reference-image pixels, not a grid count or a solver setting.

| `tracker.initialize(frame, region, padding=0)` | Sampling region | Returned coordinates |
|---|---|---|
| One point, zero padding | Rejected: zero area | — |
| One point, positive padding | Axis-aligned square | One point |
| Two points, zero padding | Axis-aligned rectangle; zero width or height is rejected | Four corners: TL, TR, BR, BL |
| Two points, positive padding | Convex hull of the two squares, typically a strip | The two original endpoints |
| Three or more points, zero padding | Convex hull; collinear selections are rejected | All input rows in input order |
| Three or more points, positive padding | Convex hull of the squares; collinear selections work | All input rows in input order |

```python
from torch_modular_tracking import Tracker

tracker = Tracker(appearance="ncc", solver="esm", warp="homography")
points = [(140, 180), (260, 210)]
initial = tracker.initialize(first_frame, points, padding=8)  # (2, 2); zero padding gives (4, 2)
current = tracker.update(next_frame)
```

**The user chose one API and no persistent selection mode.** Two unpadded points are the only output-expansion rule. Crossed click orders, interior points and repeated points are meaningful as output rows. Only the temporary hull drops duplicates, interior points and intermediate collinear points. A concave click pattern therefore samples across its indentations. Local patches, manually specified separate supports and independent point motion were outside this change.

### What happens in the tracker

1. `initialize` converts the selection to the public state dtype and device. `prepare_region(region, padding)` returns `vertices, polygon`. With positive radius `r`, the hull candidates are all four `(x ± r, y ± r)` combinations for each input. The special two-corner expansion runs only at `r == 0`.
2. `convex_hull` uses Andrew's monotone chain on one host copy of the coordinates, then constructs the result on the original device. Its turn test accounts for coordinate roundoff, as does `_edge_sides`. This prevents fractional collinear inputs from creating spurious triangles. `is_convex` checks an ordered outline; it is **not** the acceptance test for user clicks.
3. Clicks must be in frame. `masked_grid(polygon, resolution, image_shape=frame.shape[-2:])` clips the **grid extent** to the image before testing membership against the original hull. Clamping individual polygon corners would bend slanted edges. `resolution` is `(columns, rows)` before masking; boundary samples are included and x varies fastest.
4. `tracker.reference["vertices"]` holds the original output rows and `tracker.reference["points"]` holds the grid in fitting precision. `tracker.points` exposes that grid in the public dtype. The temporary hull is discarded. `tracker.template` is sampled once. Geometry preparation uses `no_grad`; template sampling respects the caller's gradient mode. Homography fitting uses double precision internally.
5. `tracker.region` projects the original output rows with the current state. `tracker(frame, state)` returns a candidate `(state, vertices)`; `update` commits a successful candidate. Every point shares one reference-to-current transformation. Do not warp the previous frame's outputs again. Solver iterations, homography centering and convergence use the sample sites rather than the selected landmarks.

The distinction between clicks and samples is essential. One point can be reported even under a homography if the surrounding texture constrains all eight parameters. In the exploratory grayscale NCC example, using just eight click intensities gave template Jacobian rank six; sampling their convex hull gave rank eight. A dense grid over a tiny or flat area still need not constrain the motion. All existing solvers, warps and appearance models use the same path.

### Running the demo

Run `python demo.py` from the repository root. It initializes on the built-in **octagon** and tracks the remaining 191 frames through affine motion, perspective, dimming and partial occlusion. `--config` accepts YAML or a supported legacy MTF config via [load_config](../torch_modular_tracking/utils/config.py). Import `torch_modular_tracking.utils.opencv` explicitly for video I/O; the tracker and config loaders work without OpenCV.

- `with opencv.open_video(path) as (frames, fps)` supplies an iterable of BGR images and releases the capture on exit. `track(frames, tracker, ...)` consumes that iterable, not a raw `cv2.VideoCapture`. It yields `(image, vertices)` for playback or scoring. `tracking_frame` converts BGR to channel-first grayscale or RGB.
- Tracking defaults to raw grayscale. Use `--rgb` for color or `--normalize imagenet` / `--normalize inception` for a fixed input transform. Playback uses the original image.
- `python demo.py examples/gel.mp4` tracks the [jar lid](../examples/gel.mp4) with 32 predefined rim points and a 21×21 box blur on the tracking input only. `--select` or `--points` overrides both the automatic rim and blur.
- `--select` opens the selector; `--points` accepts complete x/y pairs. Other videos take a positional path and require explicit points when headless. `--output` saves an annotated MP4 instead of displaying it; the headless default is `runs/<video stem>_tracked.mp4`.
- In selection, left-click adds a point, right-click undoes it, `[` and `]` adjust padding, Enter accepts a valid selection and Esc cancels. The preview uses `prepare_region`, including the two-point switch, and shows the output count. Orange dots indicate an invalid selection.
- Playback draws the tracked points. It computes boundary **indices** once from the first output using OpenCV, so it never connects arbitrary click order. The `h` key toggles this outline, which is the hull of the reported points, not the padded sampling extent. `q` or Esc exits.

### Verification and prior context

**Current regression:** `test_padded_landmarks_follow_the_print` evaluates eight points, only five on the hull, with padding 8. It requires every point to stay within 0.5 px through the first three phases, before the occluder. `test_polygon_video` checks the octagon vertices and interior samples for grayscale/RGB with raw, ImageNet and Inception inputs. See [adaptive tracking results](2026-12-16-233553-port-design-and-performance.md#adaptive-video-tracking) for measured errors and latency on the full octagon.

**Historical results:** the earlier demo refactor reported 493 passing tests and exercised selection, undo, padding and playback on a virtual display. On the former 180-frame hexagonal badge, grayscale ESM/NCC/homography gave about **0.048 px** maximum error at `(213, 192)` with padding 48 and **0.122 px** for `[(140, 180), (260, 210)]` with padding 8. Those errors belong to the old clip and are not thresholds for today's octagon.

- [Prior polygon stability study](2026-12-16-004852-polygon-tracking-stability.md) — known-motion phases, real sequence annotations and cases where a finite pose drifted under occlusion.
- [Warp geometry](2026-12-16-233524-warp-geometry.md) — how the shared motion maps the original clicks and sample sites between frames.

## How to Investigate Beyond This Document

The requested implementation and refactor are complete. For a follow-up, run from the repository root with Python 3.10+ and the demo/test extras:

```sh
python -m pip install -e ".[demo,test]"
python -m pytest -q tests/test_tracker.py tests/test_polygons.py tests/test_polygon_sequences.py
python demo.py --rgb --output runs/octagon.mp4
python demo.py --select --padding 8
python demo.py --points 213 192 --padding 48 --output runs/point.mp4
```

The `--select` command needs a desktop and GUI-enabled OpenCV. The `--output` examples also work headlessly. To regenerate the octagon if missing, run `python examples/make_polygon_stress.py`; it writes `examples/polygon.mp4`. Use the supplied MP4 for comparisons because re-encoding can change the pixels.

For a selection regression, compare `prepare_region` outputs and `tracker.points` across permutations before debugging the solver. For a tracking regression, compare the original clicks projected by the renderer's `motion(i)` against `update()` on frame `i`, using frame zero only for initialization. Check the object texture, relative motion and occlusion before treating a small optimization step as evidence of accuracy. Arbitrary scene robustness and independent motion of individual landmarks are not established by these checks.
