# MTF Python: readable tracking math and target centering

## Overview

`torch_modular_tracking` is a PyTorch port of the Modular Tracking Framework (MTF). It aligns a fixed reference patch to each new image by fitting one geometric warp, then applies that warp to the tracked vertices. The readability refactor is complete: this document records the adopted design, the reasoning behind it, and what to preserve when extending the tracker. It replaces two earlier planning notes; there is no pending rewrite.

## Relevant Files

Start with the first three entries. Links are relative to this document; run commands from the repository root.

- [FALK](../torch_modular_tracking/solvers/falk.py) — `step()` is the five-line reference for the derivative chain, solve and update.
- [Solver](../torch_modular_tracking/solvers/base.py) — `balanced_qr`, `solve`, `prepare_reference`, `_template_jacobians` and the common `forward` loop. Read [ESM](../torch_modular_tracking/solvers/esm.py) alongside it to see where averaging belongs.
- [Tracker](../torch_modular_tracking/tracker.py) — component construction, `_frame`, `initialize`, functional `forward`, committing `update`, and public pixel-space data.
- [FCLK](../torch_modular_tracking/solvers/fclk.py), [IALK](../torch_modular_tracking/solvers/ialk.py), [ICLK](../torch_modular_tracking/solvers/iclk.py) — compare each `_reference_derivatives()` and `step()` with FALK. [LMES](../torch_modular_tracking/solvers/lmes.py) adds damping and trial evaluation to ESM.
- [Warp](../torch_modular_tracking/warps/base.py), [Homography](../torch_modular_tracking/warps/homography.py), [ASRT](../torch_modular_tracking/warps/asrt.py) — geometric derivatives, right composition, exponential updates and the projected-product exception.
- [Appearance](../torch_modular_tracking/appearance/base.py), [SSD](../torch_modular_tracking/appearance/ssd.py), [NCC](../torch_modular_tracking/appearance/ncc.py), [Charbonnier](../torch_modular_tracking/appearance/charbonnier.py) — scalar cost, residual linearization, contrast normalization and robust weighting.
- [Polygon support](../torch_modular_tracking/ops/polygons.py), [sampling](../torch_modular_tracking/ops/sampling.py), [projective operations](../torch_modular_tracking/ops/projective.py) — `prepare_region`/`masked_grid`, `sample`/`sample_with_gradient`, `shift_origin`/`project_points`.
- [README](../README.md) — public options and presets. [Selection rules](2026-12-16-170648-padded-polygon-tracking.md) explain the distinction between reported vertices and sampled points.

## Detailed Explanation

### Design goal: read one step as an equation

Keep MTF's separation of motion, appearance and optimization. The readability reference was [nntracker at the revision reviewed](https://github.com/TravisBarryDick/nntracker/tree/809319aef59a618acd8a771183db5bc43aa7ff68). In the original [C++ FALK](../MTF/SM/src/FALK.cc) and [C++ ESM](../MTF/SM/src/ESM.cc), understanding a step also requires following mutable intermediate data and options for Hessians, second derivatives and damping. The Python port deliberately supports a narrower set of explicit local least-squares systems. This is a readability judgment, not a claim of full feature parity or better tracking accuracy.

Keep each algorithm recognizable in its own file. Use `solve(J, b)`, explicit tensor products and ordinary PyTorch buffers. A couple of repeated lines are preferable to hiding a formula behind a helper or a flag-driven universal solver. Share substantial mathematical operations; keep each algorithm's choices and stored quantities visible. Discuss a concrete plan and get approval before any further substantial restructuring.

### Follow the perturbation, not just the tensor shapes

Let `T` be the template intensities, `C` the current samples, `p` the pose and `δ` the small update. A small change to the pose moves a point, that motion changes its sampled intensities, and the appearance model converts those intensity changes into residual changes:

```text
δ  →  W(X, p updated by δ)  →  I(W) = C  →  r(T, C)
      J_warp                   J_image     J_residual
```

Each `J` describes the **accumulated** response to the same `δ` at zero. For a forward step with an exact residual, the chain rule gives

```text
J_warp     = ∂W/∂δ
J_image    = (∂I/∂W) J_warp
J_residual = (∂r/∂C) J_image
r(δ)       ≈ r(0) + J_residual δ
```

For example, with translation and SSD, `J_warp` is the `2×2` identity and each residual row is just `[I_x, I_y]`. A pixel with gradient `[4, 0]` and error `C−T = 2` predicts `2 + 4δx`: a half-pixel move left cancels its error, but it says nothing about vertical motion. If every row has that same blind direction, the system is rank deficient. Changing the warp changes how parameters move the pixel; changing the appearance changes how an intensity error counts.

With `N` sites, `K` channels, `D` motion parameters and `M` residuals:

```python
# FALK: here points are the solver coordinates X.
J_warp = self.warp.jacobian(points, state)              # (N, 2, D)
J_image = gradient @ J_warp                            # (N, K, D)
residual, J_residual = self.appearance.local_system(reference["template"], current, J_image)
delta = solve(J_residual, -residual)                    # (M, D) against (M,)
return state + delta
```

- `gradient` is `(N,K,2)`. Each channel has its own intensity gradient but shares the site's geometric motion. Keep sites and channels separate until the appearance model decides how to combine them. For SSD, `jacobian_rows(J_image)` produces point-major rows: `R1,G1,B1,R2,G2,B2,…`. The ±1 pixel central differences are a deliberate LK stencil, distinct from differentiating the bilinear interpolator.
- Apply the appearance derivative directly to `J_image`. A dense RGB appearance Jacobian at 2,500 sites would have 56.25 million entries. `M` need not equal `N*K`: [SSIM](../torch_modular_tracking/appearance/ssim.py) adds a mean row, while [KLD](../torch_modular_tracking/appearance/kld.py) works in histogram bins.
- `solve(J,b)` minimizes `‖J δ − b‖²`. Balance columns by their norms before QR, check rank on a detached CPU copy of the small `R`, then restore units in the original `R` and solve `R δ = Qᵀb` on the input device. This avoids squaring the condition number via `JᵀJ`. Reject nonfinite, zero or underconstrained systems; do not let interpolation noise on a flat axis manufacture rank.

### The update determines the geometric derivative

`warp.jacobian(X,p)` differentiates the additive state. `A = warp.spatial_jacobian(X,p)` differentiates the input coordinates: a single `2×2` matrix for affine-family warps, one per site for homography. `J_identity = warp.jacobian(X, warp.identity(X))` describes a small local warp at zero motion.

`warp.compose(p, δ)` applies the local warp first: `H(p) @ H(δ)`. Normally `right_jacobian = A @ J_identity`. At a current scale of two, adding one pixel to the translation moves the image one pixel; right-composing a one-pixel translation moves it two. ASRT ties its off-diagonal entries, so it overrides `right_jacobian` to differentiate the actual projected product. Direct and exponential homography increments share a derivative at zero but differ for finite steps.

| Solver | What it prepares and uses | Solve and update |
|---|---|---|
| FALK | Current gradient and additive `J_warp`; no fixed derivative | `solve(J_residual, -residual)`; add `δ` |
| FCLK | Cache `J_identity`; use current gradient and `right_jacobian` | Solve against `-residual`; right-compose `δ` |
| IALK | Cache `∇T`; solve `G A = ∇T` for the estimated current row gradient, then use the additive derivative | Solve against `-residual`; add `δ` |
| ICLK | Cache the fixed gain if possible, otherwise `J_image_T` | Solve against **positive** `residual`; compose `inverse(δ)` |
| ESM | Cache `J_identity` and either `J_residual_T` or `J_image_T` | `solve(J_esm, -residual)`; right-compose, optionally `compose_exp` for homography |
| LMES | Same derivatives as ESM; check rank before damping | Solve a damped system and right-compose a trial; accept only a valid sample grid with nonincreasing appearance cost |

IALK uses `torch.linalg.solve(..., left=False)` and flattens the right-hand sides when all sites share `A`. Spatial transport leaves the gradient in template intensity units. For the NCC family, IALK multiplies `J_image` by `contrast_ratio(T,C)` (current standard deviation divided by template standard deviation) before `local_system`, independently per channel for `per_channel_ncc`.

LMES minimizes `‖Rδ + Qᵀr‖² + λ‖Dδ‖²`, where `D` contains the column norms of `R`. Damping resets each frame. A worse or invalid trial increases damping and retries from the same pose; acceptance decreases it. Exhausting `max_trials` retains the pose at the start of that iteration. A zero step can therefore indicate rejected trials.

### Why ESM has two branches and ICLK has a different sign

`Solver.prepare_reference` collects the tensors returned by `_reference_derivatives`. For ICLK and ESM, `_template_jacobians` calculates `J_identity → J_image_T`. When `appearance.template_linearization == "at_match"`, `appearance.local_system(T, T, J_image_T)` supplies `J_residual_T`. This is the **forward-oriented** derivative `(∂r(T,C)/∂C at C=T) J_image_T`: only the second argument varies. With `"per_pair"`, the fixed derivative chain stops at `J_image_T`.

| Appearance behavior | ESM | ICLK |
|---|---|---|
| `at_match`: SSD, NCC, ZNCC, per-channel NCC, SPSS, SSIM, SCV | Linearize current samples first, then `J_esm = (J_residual_T + J_residual) / 2`. | Factor `J_residual_T = QR` once; store `gain = R⁻¹Qᵀ` via a triangular solve. Apply `gain @ residual.flatten()`. |
| `per_pair` (default): RSCV, SAD, Charbonnier, Geman–McClure, KLD, MI, CCRE | Form `J_mean = (J_image_T + J_image) / 2`, then linearize it once with the same pair-dependent weights. | Linearize `J_image_T` with the current pair and solve afresh. |

ESM averages **exactly once**. The explicit `if/else` makes this visible without knowing how two optional buffers were initialized. ICLK moves the template: its local error is `r − J δ`, so the positive right-hand side and inverse composition belong together. Do not negate the stored derivative.

### Scalar objective versus the local solve

`Appearance.forward(T,C)` validates aligned, nonempty vectors or `(N,K)` patches and returns `½‖residual(T,C)‖²`. The default `local_system` differentiates the residual along each motion direction using `torch.vmap` over `torch.func.jvp`. SSD returns the rows of `J_image` directly for `C−T`. NCC centers each derivative column, removes its component along the normalized current patch and divides by contrast. The [appearance handoff](2026-12-16-213715-appearance-and-gpu-plan.md) gives the scaling and extension rules.

[SAD](../torch_modular_tracking/appearance/sad.py), Charbonnier and [Geman–McClure](../torch_modular_tracking/appearance/geman_mcclure.py) hold the weights fixed in the local solve. They apply `sqrt_weight` to the error and `sqrt_weight[..., None]` to `J_image` before flattening. Robust and [histogram-based](../torch_modular_tracking/appearance/_histogram.py) objectives provide their actual scalar loss separately. At smooth points check `J_residual.T @ residual ≈ J_image.reshape(-1,D).T @ grad_C(loss).flatten()`. The local `½‖r‖²` need not equal the actual loss.

### Target centering changes coordinates, not samples

Build one image-aligned grid over the support bounding box and retain sites inside or on the polygon. `resolution=(columns, rows)` is the density **before** masking. Thin targets may need a denser grid. Use the actual retained sites, not the mean of the input vertices, for the fixed origin:

```python
center = points.mean(dim=0)       # once at initialization for centered homographies
X = points - center              # optimization coordinates, still in pixels
```

`points` are global reference pixels. With `center_target=False`, or for any lower-DOF warp, `X = points`. Select the option on the solver, e.g. `Tracker("ncc", {"name": "esm", "center_target": False}, "homography")`. The default is centered homography optimization.

Subtracting the mean is enough for the points but not for a global homography seed. With `T(c)` denoting translation by `c`, preserve the same motion in both coordinate systems:

```text
entry:     H_c = T(−c) H T(c)
sampling:  image_pixels = points + (warp(X, pose) − X)
exit:      H = T(c) H_c T(−c)
```

`shift_origin()` does the two conversions outside the loop. It is not the compositional update. Adding displacement to the original pixels keeps identity exact at image borders. Keep horizon, singularity and bounds checks. Stop on RMS pixel displacement over **all sites**: a homography can fix three triangle vertices and move the interior. `epsilon=0` requests a fixed iteration count.

Why centering matters: the perspective columns contain `x²`, `xy`, `y²` at identity. Write `x = c_x + u` for a site on a small, distant target. In `x² = c_x² + 2c_x u + u²`, the large constant and linear terms look like translation and affine motion. Centering leaves `u²` visible. Column balancing can equalize column lengths but cannot separate nearly parallel columns.

In an earlier small-target 1080p experiment, the column-balanced condition number was about `406,255` for raw or image-size-scaled coordinates and `2.27` after centering. The five direct solvers succeeded on `64/120` small translations without centering and `120/120` with it. These are historical synthetic results, not general accuracy guarantees. RMS rescaling added no measured benefit after column balancing. Do not restore unit-square normalization, DLT/projective grids, per-step basis arguments or a coordinate-management class.

### Tracker lifecycle and precision

- Supply a `(1,H,W)` grayscale or `(3,H,W)` RGB tensor. The caller owns preprocessing. `initialize()` fixes the raw template and resets motion to identity. A failed reinitialization must leave the previous target usable, including the channel count of per-channel NCC.
- `state, vertices = tracker(frame, seed)` refines a global pixel pose without committing it. Initialize outside inference mode for gradients through both frames and the seed. `tracker.update(frame)` runs in inference mode from the last accepted pose and commits only on success.
- `Tracker._frame()` converts directly to `float64` for homography and tracker precision otherwise. Avoid a `float64 → float32 → float64` round trip for input frames or seeds. `tracker.reference["points"]` holds fit coordinates; public `points`, `state` and vertices use tracker precision. Centering is independent of precision.
- `tracker.reference` reads the current nonpersistent buffers, which `.to()` can replace. At solver level, `reference = solver.prepare_reference(frame, points)` and `solver(next_frame, reference, seed)` allow alternating between independently prepared targets.
- Choose dtype before initialization. Device-only transfers work through ordinary PyTorch buffers. Downcasting an initialized homography with `.float()` also downcasts its cached data: call `initialize()` again. A dtype mismatch raises a clear error. The custom `Tracker._apply()` override was deliberately removed.

## Further Comments

- The readability work (`f82bbc6`) preceded the unified polygon API (`f291547`) and the appearance refactor (`e08f05a`, `5a507ac`). `Tracker.initialize(frame, region, padding=0)` preserves click order and samples the convex hull. Only two unpadded points expand into a rectangle. Positive padding also supports single points and collinear selections.
- Related notes: [original MTF conventions](2026-12-15-175214-mtf-core-design.md), [warp geometry](2026-12-16-233524-warp-geometry.md), [port design and performance](2026-12-16-233553-port-design-and-performance.md) and [polygon stability experiments](2026-12-16-004852-polygon-tracking-stability.md).
- **Historical checks at the readability stage:** 479 tests passed. The five undamped homography solvers passed CPU → CUDA → CPU moves and downcast/reinitialization checks. A 280-case comparison matched one-step poses, vertices and gradients across those five solvers, fourteen appearances, grayscale/RGB and both centering modes. These results predate LMES.

## How to Investigate Beyond This Document

From the repository root with the demo and test extras installed:

```sh
git status --short
grep -rnE --include='*.py' 'prepare_region|masked_grid|center_target|J_residual_T|J_esm|contrast_ratio|local_system' torch_modular_tracking tests
python -m pytest -q
git diff --check
```

- [Component tests](../tests/test_components.py) compare derivatives with finite differences of the actual update and cover exponential ESM. [Appearance tests](../tests/test_appearance.py) check costs, directional gradients and robust weighting. If a step changes unexpectedly, trace one SSD case, then NCC and a pair-dependent model.
- [Geometry tests](../tests/test_geometry.py) exercise distant targets, global seeds, RGB ramps in both coordinate modes and exact borders. [Tracker tests](../tests/test_tracker.py) cover state, failure and autograd. [Configuration tests](../tests/test_config.py) exercise the ESM preset on coordinate ramps.
- [Polygon tests](../tests/test_polygons.py) and [sequence tests](../tests/test_polygon_sequences.py) check hulls, padding, known motion and sparse real-sequence labels. If selection changes the result unexpectedly, compare `prepare_region` outputs and the retained sample grid before debugging the solver.
