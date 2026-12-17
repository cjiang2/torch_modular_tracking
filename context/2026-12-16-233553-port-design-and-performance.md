# MTF port: design review and tracking performance

## Overview

`torch_modular_tracking` is a differentiable PyTorch implementation of the direct registration core of the C++ Modular Tracking Framework (MTF). The user asked whether the port achieves useful tracking performance while staying small, readable and easy to change. **Review conclusion: yes for single-target, local alignment on the tested workloads.** The recommendation is to keep the core stable and let concrete applications justify additional complexity; this review did not request a new implementation.

## Relevant Files

All paths are relative to the repository root. For the shortest reading path, follow `Tracker.update → Tracker.forward → Solver.forward → FALK.step`.

- [README.md](../README.md) — public usage, tensor layouts, presets and how to write a custom appearance. [tracker.py](../torch_modular_tracking/tracker.py) — small name-to-class maps, reference preparation, candidate evaluation and commitment.
- [solvers/base.py](../torch_modular_tracking/solvers/base.py) — `prepare_reference`, `_template_jacobians`, shared iteration, `balanced_qr` and `solve`. [FALK](../torch_modular_tracking/solvers/falk.py) gives the simplest step; [ICLK](../torch_modular_tracking/solvers/iclk.py) and [ESM](../torch_modular_tracking/solvers/esm.py) explain which reference quantities can be reused. [LMES](../torch_modular_tracking/solvers/lmes.py) adds damping and trial acceptance to ESM.
- [appearance/base.py](../torch_modular_tracking/appearance/base.py), [SSD](../torch_modular_tracking/appearance/ssd.py) and [NCC](../torch_modular_tracking/appearance/ncc.py) — `residual`, `forward` and `local_system`, including the automatic derivative and two analytical shortcuts.
- [Warp handoff](2026-12-16-233524-warp-geometry.md) — eight models, parameter order, solver coordinates, ASRT projection and validation. [ops/polygons.py](../torch_modular_tracking/ops/polygons.py) and [ops/sampling.py](../torch_modular_tracking/ops/sampling.py) separate region selection from interpolation.
- [demo.py](../demo.py), [default.yaml](../configs/default.yaml), [esm_ncc_ist.yaml](../configs/esm_ncc_ist.yaml) and [make_polygon_stress.py](../examples/make_polygon_stress.py) — current demo, presets and known octagon motion.
- [benchmarks/polygons.py](../benchmarks/polygons.py) — `images`, `REGIONS`, `landmarks`, `trial`, `summarize`. [Landmark labels](../benchmarks/polygon_landmarks.csv) and [earlier sequence results](../benchmarks/polygon_results.csv) give the evaluation basis.
- [benchmarks/models.py](../benchmarks/models.py) — `sequence`, `targets` and `corners` for controlled inputs. [native_run](../benchmarks/run.py) feeds those frames to the [original C++ driver](../benchmarks/mtf_native.cc). The Python kernels in the older [tracking.csv](../benchmarks/tracking.csv) predate the production `Tracker`.
- [Tracker tests](../tests/test_tracker.py), [appearance tests](../tests/test_appearance.py), [polygon tests](../tests/test_polygons.py) and [sequence tests](../tests/test_polygon_sequences.py) — state transitions, differentiability, independently rendered motion and longer sequences.

## Detailed Explanation

### Design decision

The useful part of MTF is the ability to vary **motion, matching and optimization** independently where the mathematics permits. Original MTF also tried to share broad interfaces across gradient methods, particle filters, nearest-neighbor search and composite trackers. For example, [AppearanceModel.h](../MTF/AM/include/mtf/AM/AppearanceModel.h) exposes ordered initialization and mutation, likelihoods, distance features, learning and optional methods that throw. [ICLK.cc](../MTF/SM/src/ICLK.cc) illustrates the associated cache and call-order responsibilities. See the [original MTF notes](2026-12-15-175214-mtf-core-design.md) for the full rationale and equations.

The port refines one pose against a fixed reference by solving a small local least-squares problem. The benchmark revision (`6bcd5e6`) had **eight warps, fourteen appearance models and five solvers** (FALK, IALK, FCLK, ICLK, ESM). The working tree reviewed after benchmarking also registers a sixth solver, **LMES**. All ESM rows below refer to undamped ESM.

Python `lmes` means Levenberg–Marquardt ESM. It checks rank before damping, evaluates the actual appearance cost at each proposed pose and retries invalid or cost-increasing steps with more damping. The [legacy importer](../torch_modular_tracking/utils/legacy_config.py) selects it for `mtf_sm esm` with `leven_marq 1`. C++ `mtf_sm lmes` names a different algorithm, an LMS grid tracker followed by ESM. Importing it warns that the grid stage is omitted.

| Responsibility | Where it lives | Why this matters |
|---|---|---|
| Target selection and state | `Tracker` | `initialize` builds a complete reference before replacing the old one. `forward(frame, state)` evaluates a candidate; `update(frame)` commits only a successful result. |
| Geometry and sampling | `Warp` and `ops` | A padded point, rectangle, polygon or set of landmarks becomes one sample grid. RGB and grayscale use the same geometry and solvers. |
| Appearance | `Appearance.local_system(T, C, J_image)` | Returns a residual vector and a matrix with one column per motion parameter. The solver need not know how a model normalizes pixels or estimates weights. |
| Optimization | Shared `Solver.forward` and a short `step` per method | Sampling, bounds, stopping and solve checks are shared. The derivative choice, sign and way of applying a step are visible in each solver. |

The clearest readability check is [FALK](../torch_modular_tracking/solvers/falk.py) versus [FCLK](../torch_modular_tracking/solvers/fclk.py): the geometric derivative and update rule change; the appearance and solve stay the same. The fixed reference is an explicit dictionary of tensors, including only the derivatives needed by that solver. The tracker registers those tensors as nonpersistent buffers for device moves. A solver can also be called directly as `solver(frame, reference, seed)` with independently prepared references.

```python
from torch_modular_tracking import Tracker
from torch_modular_tracking.utils import load_config

tracker = Tracker(**load_config("configs/default.yaml"))
vertices = tracker.initialize(first_frame, points, padding=0)
candidate, preview = tracker(next_frame, tracker.state)  # stored pose unchanged
vertices = tracker.update(next_frame)                    # refines from stored pose and commits
```

The last two calls illustrate alternative ways to process the same frame; use one per frame in a normal loop. Frames are `(1,H,W)` or `(3,H,W)` tensors with consistent shape and intensity scale. The bare `Tracker()` defaults to FALK/SSD/translation; **the demo preset** is ESM/NCC/homography. Use `torch.inference_mode()` for inference-only initialization and playback. For gradients through the reference, initialize with gradients enabled and use functional calls.

### Where complexity is justified

- A new least-squares appearance can define only `residual(T,C)`. The base `local_system` uses `torch.func.jvp` with `torch.vmap` over the motion directions of `J_image`, avoiding a dense pixel-by-pixel Jacobian. SSD and NCC have exact analytical paths. Subclass `Appearance` directly when changing residual semantics; an inherited analytical shortcut could otherwise differentiate the wrong residual.
- Robust and information objectives may supply a separate local approximation. Check that `A.T @ r` matches the directional gradient of the scalar loss at smooth points. The surrogate's squared norm need not equal the true loss.
- `template_linearization` is a mathematical choice. With `at_match`, ICLK precomputes a gain and ESM averages residual Jacobians. With `per_pair`, ICLK relinearizes with the current pair and ESM averages image Jacobians before applying pair-dependent weights. [IALK](../torch_modular_tracking/solvers/ialk.py) explicitly compensates for NCC contrast. Keeping these distinctions visible is preferable to adding generic dispatch layers.
- Centered double-precision homography fitting, column-balanced QR and a rank check on the small triangular factor help distinguish an underconstrained fit from a useful estimate. `TrackingError` preserves the previous pose on rejected updates. **A numerically valid pose can still drift.** The tracker provides local registration, not a confidence or reacquisition system.

### Measured performance

#### Native C++ vs. PyTorch CPU vs. PyTorch GPU

**Median / p95 milliseconds per frame update** (lower is better). All three backends tracked the same single target in 640×480 grayscale frames, using a 50×50 grid and five fixed iterations. Each timing covers 192 updates: six passes of 32 frames after two warm-up passes.

| Homography workload | Native MTF C++ (CPU) | PyTorch CPU | PyTorch GPU | Corner RMS, all three (px) |
|---|---:|---:|---:|---:|
| ICLK + SSD | 0.087 / 0.102 | 0.752 / 0.780 | 2.244 / 2.422 | 0.00307 |
| ESM + NCC | 0.382 / 0.387 | 3.075 / 3.148 | 5.307 / 5.375 | 0.00308 |

**For one target, CPU is the faster PyTorch choice.** Native C++ was about 8–9× faster than PyTorch CPU at the median. PyTorch GPU took 3.0× the CPU time for ICLK and 1.7× for ESM. All three achieved the same corner RMS against known motion to the precision shown. This comparison does not predict batched throughput.

**Measurement conditions:** fresh runs of native MTF `a50d12f` and the public `Tracker.update` at `6bcd5e6`, PyTorch 2.14.0 in eager inference mode. Hardware: Ryzen 9 9950X (one compute thread pinned to logical CPU 6) and a **Blackwell GPU**. Frames were already on the target device. GPU timing synchronized after initialization and at the end of every timed update. Times include the port's internal precision conversion and validation, excluding decoding, frame upload, initialization, output readback, scoring and display.

The workloads are comparable, but the equations differ: native ESM uses `DiffOfJacs` + `SumOfSelf`; the port uses a mean Jacobian. Coordinate bases, checks and linear solves also differ. The older prototype timings in `benchmarks/tracking.csv` should not be used for the production port.

#### Adaptive video tracking

The native timing driver takes four corners and samples a rectangular grid. The following polygon workloads therefore compare the two PyTorch devices only. Each ran one continuous trajectory with ESM/NCC, a 60×60 grid before masking, 20 iterations maximum and a 0.01 px RMS sample-motion tolerance. `book3` used IST; the others used a direct homography.

| Input | Updates / scored frames | PyTorch CPU median / p95 (ms) | PyTorch GPU median / p95 (ms) | RMS (px) | Worst point (px) |
|---|---:|---:|---:|---:|---:|
| Octagon with occlusion, gray | 191 / 191 | 3.15 / 4.67 | 4.65 / 7.35 | 0.396 | 4.54 |
| Octagon with occlusion, RGB | 191 / 191 | 5.18 / 7.62 | 6.13 / 8.93 | 0.389 | 4.22 |
| `box`, gray | 200 / 8 | 3.01 / 7.20 | 4.68 / 10.89 | 2.66 | 8.53 |
| `book3`, gray | 310 / 6 | 1.22 / 1.95 | 2.37 / 3.62 | 5.99 | 14.95 |

CPU and GPU landmark coordinates differed by less than 0.00002 px on scored frames. RMS is over scored points and frames, excluding initialization. `box` and `book3` use sparse hand labels. Neither device hit the iteration cap. The octagon recovered to 0.020 px final-frame RMS in grayscale and 0.023 px in RGB despite transient occlusion error. All p95 update times were below the 16.67 ms budget for 60 FPS; total application latency depends on the rest of the pipeline.

**Clip identity:** the measured [polygon video](../examples/polygon.mp4) is the 192-frame octagon (SHA-256 prefix `0c7f2ed3c6ad5f1f`). The earlier 180-frame hexagonal badge and the [gel video](../examples/gel.mp4) are outside this comparison.

## Further Comments

- [Stability report](2026-12-16-004852-polygon-tracking-stability.md) — preset comparisons, silent drift under occlusion, oscillation and sparse-label limitations. [Selection and demo](2026-12-16-170648-padded-polygon-tracking.md) explains the tracked landmarks and the sample grid.
- [Appearance linearization and GPU efficiency](2026-12-16-213715-appearance-and-gpu-plan.md) — the implementation at `5a507ac`, migration from solver-selected derivatives, analytical SSD/NCC, template policies and the historical `e08f05a` GPU trace. [Tracking math](2026-12-16-162028-readable-tracking-math.md) derives the solver equations.
- Keep the core focused. Add another solver abstraction, execution backend or caching layer only for a measured application need. Treat recovery, template adaptation and multi-target orchestration as separate application requirements. No architecture rewrite is pending.

## How to Investigate Beyond This Document

Use the repository root and Python 3.10+ with `python -m pip install -e ".[demo,test]"` if needed. The workspace included untracked documentation, tests, benchmarks, data and the optional `MTF/` checkout, so verify availability after a fresh clone.

```sh
python -m pytest -q tests/test_appearance.py tests/test_components.py tests/test_tracker.py
python -m pytest -q tests/test_polygon_sequences.py::test_demo_recovers_after_occlusion tests/test_polygon_sequences.py::test_hand_marked_sequences
```

For a CPU check of the adaptive table, run this in Python from the root. Set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` before starting Python. The real-sequence rows require [the two image directories](../data/0_Easy/); omit them if absent.

```python
import cv2, torch
from benchmarks import polygons as b
from torch_modular_tracking.utils import load_config
from torch_modular_tracking.utils.opencv import tracking_frame

cv2.setNumThreads(1)
torch.set_num_threads(1)
for name, preset, rgb in [("stress", "default", False), ("stress", "default", True),
                          ("box", "default", False), ("book3", "esm_ncc_ist", False)]:
    frames = [tracking_frame(image, rgb) for image in b.images(name)]
    cfg = load_config(f"configs/{preset}.yaml")
    rows, failure = b.trial(frames, b.REGIONS[name], b.landmarks(name), cfg)
    print(name, rgb, b.summarize(rows, failure))
```

Expect 191, 191, 200 and 310 updates respectively. `b.trial` is CPU-only. To time the GPU, move `Tracker(**cfg)` and frames to `cuda` before initialization, then use the synchronized loop below with `roi = b.REGIONS[name]`. For each labeled frame `i > 1`, project the reference landmarks from `b.landmarks(name)[1]` using `poses[i-2]` (one-based frame numbers). Check the iteration cap, worst and final errors alongside p95. The sequence regressions require octagon peak error below 0.5 px before occlusion, below 10 px throughout and below 0.5 px at the end; sparse RMS limits are 5 px for `box` and 8 px for `book3`.

To repeat the **three-way controlled comparison**:

1. Use `images, motion = sequence(32)` from [models.py](../benchmarks/models.py), `roi = corners(targets())[0].T.copy()` and `truth = corners(motion[1:] @ targets()).transpose(0,2,1)`.
2. Build the [native target](../benchmarks/Makefile) with `make -C benchmarks native`. With `benchmarks/` on `sys.path`, call `native_run(args, images, side=50, epsilon=0.)` from [run.py](../benchmarks/run.py). Set `args.build` to the build directory as a `Path`, `native_lib` to the library directory or `None`, `frames=32`, `iters=5`, `warm=2`, `repeat=6`. For each result key (`"ic"`, `"esm"`), unpack `time_us, positions`. Use `time_us / 1000` for milliseconds and `positions[:,0].transpose(0,2,1)` for corners in the same order as `truth`.
3. For `("iclk","ssd")` and `("esm","ncc")`, run `Tracker(model, {"name": method, "max_iters": 5, "epsilon": 0}, "homography", resolution=(50,50)).to(device)` on both `cpu` and `cuda`. Prepare `torch.from_numpy(images)[:, None].to(device).unbind()` once. Under `torch.inference_mode()`, reinitialize on frame zero for each of eight passes and discard timings from the first two. Compare returned corners to `truth` by RMS Euclidean point distance.

```python
from time import perf_counter_ns

tracker.initialize(frames[0], roi)
on_gpu = frames[0].is_cuda
if on_gpu:
    torch.cuda.synchronize()
milliseconds, poses, corners_out = [], [], []
for frame in frames[1:]:
    start = perf_counter_ns()
    vertices = tracker.update(frame)
    if on_gpu:
        torch.cuda.synchronize()
    milliseconds.append((perf_counter_ns() - start) / 1e6)
    poses.append(tracker.state)
    corners_out.append(vertices)
```

Pool all 192 measured times per backend and workload before taking the median and p95. For adaptive video use a single pass with the preset's stopping rule instead. If results diverge, check clip identity, color conversion, grid, stopping rule and timing boundaries first.
