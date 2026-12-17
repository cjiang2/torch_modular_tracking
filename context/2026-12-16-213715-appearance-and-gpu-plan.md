# Appearance linearization and GPU efficiency: implementation and measurements

## Overview

`torch_modular_tracking` fits one warp to image samples from a fixed reference. **The four changes proposed in the original plan are implemented in `5a507ac`.** Each appearance model owns its local least-squares system. Residual-only models get automatic derivatives; SSD and the NCC family provide exact analytical derivatives. An explicit template policy determines how ICLK and ESM use those derivatives.

**Performance:** in the [three-way comparison at `6bcd5e6`](2026-12-16-233553-port-design-and-performance.md#measured-performance), native C++ was fastest and PyTorch CPU beat PyTorch GPU for one target. The GPU trace below predates the changes. Use it to design a new measurement, not to estimate current kernel costs.

## Relevant Files

- [Appearance base](../torch_modular_tracking/appearance/base.py) — `forward`, `residual`, `local_system`, `jacobian_rows`, `_forward_ad` and the default `template_linearization`. The [custom model examples](../README.md#write-a-residual-once) show both automatic and analytical derivatives.
- [Solver base](../torch_modular_tracking/solvers/base.py) — `prepare_reference`, `_template_jacobians`, the iteration loop, `balanced_qr` and `solve`. [ICLK](../torch_modular_tracking/solvers/iclk.py) and [ESM](../torch_modular_tracking/solvers/esm.py) show how the template policy affects each step.
- [Appearance tests](../tests/test_appearance.py) and [component tests](../tests/test_components.py) — learnable residuals, analytical overrides, exposure invariance, directional derivatives and inference-mode SSIM.
- [SSD](../torch_modular_tracking/appearance/ssd.py), [NCC](../torch_modular_tracking/appearance/ncc.py), [PerChannelNCC](../torch_modular_tracking/appearance/per_channel_ncc.py), [ZNCC](../torch_modular_tracking/appearance/zncc.py) — specializations. [SCV](../torch_modular_tracking/appearance/scv.py) and [RSCV](../torch_modular_tracking/appearance/rscv.py) illustrate different policies despite inheritance.
- [FALK](../torch_modular_tracking/solvers/falk.py), [FCLK](../torch_modular_tracking/solvers/fclk.py), [IALK](../torch_modular_tracking/solvers/ialk.py) — current-image vs transported derivatives; IALK already applies NCC contrast correction.
- [Tracker](../torch_modular_tracking/tracker.py), [sampling](../torch_modular_tracking/ops/sampling.py), [warp checks](../torch_modular_tracking/warps/base.py), [homography](../torch_modular_tracking/warps/homography.py), [projective checks](../torch_modular_tracking/ops/projective.py) — frame conversion, reference lifetime, small device transfers and validation.
- [Tracking math](2026-12-16-162028-readable-tracking-math.md) — derivative chain, update signs, target centering and reference lifetime. [Tracker tests](../tests/test_tracker.py) and [sequence tests](../tests/test_polygon_sequences.py) cover gradients, failure behavior and video regressions.
- [Controlled input](../benchmarks/models.py), [native driver](../benchmarks/mtf_native.cc), [video trials](../benchmarks/polygons.py) and [demo preset](../configs/default.yaml) — compare the production `Tracker` on matched inputs. The [older speed tables](../benchmarks/SPEED.md) time separate prototypes.

## Detailed Explanation

### One appearance-owned local system

For template `T`, current patch `P` and image derivative `J_image = gradient @ J_warp`, call **`r, A = model.local_system(T, P, J_image)`**. With `N` sites, `C` channels and `D` motion parameters, `J_image` has shape `(N,C,D)` or `(N,D)` for vector patches. The outputs are `(M,)` and `(M,D)` in matching row order; `M` need not equal `N*C`.

- **Least squares:** define `residual(T, P)` on a subclass of `Appearance`. `model(T, P)` validates the patches and returns `½‖r‖²`. By default `local_system` differentiates `residual(T, P + J_image @ δ).flatten()` at `δ = 0`. It uses `torch.func.jvp` on the current patch and `torch.vmap` over the motion directions, sharing the residual across columns without building a dense pixel Jacobian.
- **Gradient modes:** `_forward_ad()` enables forward AD inside inference mode without recording a reverse graph. `A.to(r)` handles promoted tangents. For gradients through the template, current frame and seed, initialize with gradients enabled and call `tracker(frame, seed)`. `update` is inference-only.
- **Other objectives:** SAD, Charbonnier, Geman–McClure, KLD, MI and CCRE define their own `forward` and local approximation. For example, IRLS holds weights fixed during the solve. Differentiating through the weights would change the step. At smooth points check `A.T @ r ≈ J_image.reshape(-1,D).T @ grad_P(loss).flatten()`; the local squared norm need not equal the true loss.

**Migration from `e08f05a`:** remove `autodiff` from solver options. Replace `solver.local_system`, `jacfwd` and `fast_jacfwd` calls with `model.local_system(T, P, J_image)`. Replace `reuse_template_jacobian = True` with `template_linearization = "at_match"` and `False` with `"per_pair"`. Solver construction rejects the old attribute and invalid policy names. `torch.func.jacfwd` remains an independent check in the tests.

### Template derivatives in ICLK and ESM

`template_linearization` selects **where to evaluate the derivative**, independently of how it is computed. `Solver.prepare_reference` asks `_template_jacobians` for the template side when the solver needs it.

| Policy | Models | ICLK | ESM |
|---|---|---|---|
| `at_match` | SSD, NCC family, SPSS, SSIM, SCV | At initialization compute `A_T` at `(T,T,J_T)` and its balanced-QR gain. Each step uses `gain @ residual(T,P).flatten()` and inverse composition. | Average **residual** Jacobians `(A_T + A_P)/2`. |
| `per_pair` | Default custom models, RSCV, robust and information objectives | Keep `J_T`, evaluate the pair system with it and solve against **positive** `r` before inverse composition. | Average **image** Jacobians `(J_T + J_P)/2` first; evaluate one pair system so both sides use the same weights. |

Here `J_T` and `J_P` are image Jacobians. At a perfect match perturb only the second argument, even when both tensors are the same object. `at_match` requires a usable residual for ICLK. RSCV overrides SCV's policy because its bins depend on current intensities. [LMES](../torch_modular_tracking/solvers/lmes.py) uses the ESM derivative and checks the actual appearance cost of damped trial steps. The timings below cover undamped ESM.

**Why this matters:** for a true 0.4 px translation at double exposure, the one-step NCC estimates were 0.4032 px ESM and 0.4028 px ICLK with the match derivative. Forcing pair evaluation gave 0.5369 and 0.8068 px. Test exposure invariance from the same seed, not just final convergence after multiple iterations.

### Exact SSD and NCC derivatives

- **SSD:** the derivative of `P − T` with respect to `P` is identity. The model returns `(P − T).flatten()` and `jacobian_rows(J_image)` directly.
- **NCC:** `_residual_terms` normalizes both patches, rejects insufficient contrast with `TrackingError` and supplies the terms shared by `residual` and `local_system`. `PerChannelNCC` and `ZNCC` inherit the same projection:

```text
v, u  = normalized template and current columns
n     = current centered L2 norm per column
s     = _scale(u)
Q     = J_image reshaped to (*u.shape, D), then centered along axis 0
r     = flatten(s * (u - v))
A     = jacobian_rows(s * (Q - u[...,None] * sum₀(u[...,None] * Q)) / n[:,None])
```

Joint NCC uses one column, per-channel NCC one per channel with `s = 1/√C`, and ZNCC `s = √u.numel()`. The scale applies to **both** outputs. IALK multiplies the transported image derivative by `contrast_ratio(T,P)` before this call; dividing again by template contrast would double-correct exposure. SSIM, SPSS, SCV, RSCV and residual-only custom models use the automatic path.

For a new residual, subclass `Appearance` directly. Changing only `residual` in an SSD or NCC subclass can silently leave the inherited analytical derivative or template policy inconsistent with the new objective.

### Measured tracking latency

Median milliseconds per update, single target, 640×480 grayscale float32 frames, 50×50 sites, five fixed homography steps. Native MTF `a50d12f` and the public PyTorch `Tracker` at `6bcd5e6` each ran 192 timed updates after two warm-up passes. PyTorch 2.14.0, one CPU thread on a Ryzen 9 9950X, Blackwell GPU with frames resident and synchronization after each update. Decoding, transfers of input frames, initialization and scoring are excluded.

| Workload | Native C++ (CPU) | PyTorch CPU | PyTorch GPU | Corner RMS, all three (px) |
|---|---:|---:|---:|---:|
| ICLK + SSD | 0.087 | 0.752 | 2.244 | 0.00307 |
| ESM + NCC | 0.382 | 3.075 | 5.307 | 0.00308 |

Native ESM uses `DiffOfJacs` + `SumOfSelf`; the port uses a mean Jacobian. These are matched workloads with different equations. The [performance review](2026-12-16-233553-port-design-and-performance.md#measured-performance) gives p95 latency, adaptive video results and the full timing procedure. These single-target measurements do not predict batched throughput.

**What changed since the plan:** ESM/NCC median latency fell from 8.609 to 3.075 ms on CPU and from 13.182 to 5.307 ms on GPU across the two studies. The production measurements include the analytical derivative **and** the following changes from `5a507ac`, so the difference cannot be attributed to any single optimization:

- `balanced_qr` factors the column-balanced system on the input device. Only the rank decision uses `R.detach().cpu()` (at most 8×8 for built-in warps), with `rtol = max(√M, D) · eps`. The differentiable solve uses the original factor with column units restored.
- `valid_scale` reads a scalar once to check finiteness and magnitude for warp determinants and homography normalization. Projection, bounds and contrast checks still reject invalid inputs.
- `Tracker._frame` skips the finite scan for `uint8`. For other inputs it checks the maximum absolute value **after** conversion to working precision. Homography fits use float64.

### Historical baseline and GPU trace

The original investigation compared the default and batched-JVP options at `e08f05a` with the pre-autograd revision `f291547`. These are **historical** median milliseconds per update on the controlled workload. A dash means no result was recorded.

| Workload | CPU `f291547` | CPU `e08f05a` | CPU batched JVP | GPU `f291547` | GPU `e08f05a` | GPU batched JVP |
|---|---:|---:|---:|---:|---:|---:|
| ICLK + SSD | 1.127 | 1.148 | 1.143 | — | 2.817 | — |
| FALK + SSD | 2.574 | 5.318 | 4.361 | — | 9.525 | — |
| ESM + NCC | 3.445 | 8.609 | 7.643 | 7.543 | 13.182 | 12.179 |

At `e08f05a`, CPU instrumentation attributed 4.95 of 8.57 ms to appearance linearization for ESM/NCC and 2.30 of 5.30 ms for FALK/SSD. ICLK/SSD already precomputed its gain. Changing the automatic derivative alone recovered only part of the ESM/NCC regression.

Nsight Systems 2025.3.2 recorded five warmed updates per case. Profiling increased latency; **these are not timings or kernel counts for `5a507ac` or later**. Coverage is the union of kernel intervals divided by the traced update span, not occupancy. Stream counts exclude the final measurement synchronization.

| Per update | Traced ms | Kernels | Kernel ms | Coverage | `cudaStreamSynchronize` | Device→host / host→device copies |
|---|---:|---:|---:|---:|---:|---:|
| ICLK + SSD, `e08f05a` | 4.78 | 682 | 0.85 | 18% | 80 | 68 / 12 |
| ESM + NCC, `e08f05a` | 16.34 | 1,082 | 4.73 | 29% | 95 | 78 / 17 |
| ESM + NCC, `e08f05a` batched JVP | 15.19 | 1,027 | 4.65 | 31% | 95 | 78 / 17 |
| ESM + NCC, `f291547` analytical | 10.01 | 932 | 4.53 | 45% | 95 | 78 / 17 |

- For default ESM at `e08f05a`, the median kernel lasted 1.09 µs and 85% launched ≤32 blocks. The 95 explicit stream waits totaled **0.32 ms**. Counting waits alone misses host work and blocking inside library calls. The previous revision was faster at the same wait count.
- In one detailed ESM range, `local_system` took **7.00 ms host span** for 295 kernels totaling **0.51 ms device time**. `balanced_qr` took **4.33 ms host span** and **3.38 ms device time**, including 1.52 ms for QR and 1.78 ms for `matrix_rank`. These are nested and overlapping measurements, not additive wall-time savings.
- The 95 stream waits broke down as: frame 1, validation of determinant 14, homography normalization 14, projection 12, bounds 14, sampling 10, NCC 10, balanced QR including rank 20. The 17 host→device copies totaled just 584 bytes: seven bounds vectors and ten sampling scale/offset tensors. The 78 device→host reads totaled 93 bytes. Latency matters more than bandwidth here.
- Reading `tracker.reference` averaged 1.68 µs; 100 traced reads issued zero GPU operations. `_build` runs only during construction. The trace supplied little reason to redesign either interface.

## How to Investigate Beyond This Document

**Verification during this refresh:** `python -m pytest -q` passed 655 tests with one PyTorch `torch.jit.script` deprecation warning. This was the `6bcd5e6` working tree including the later LMES changes. To check specific areas from the repository root with the [demo and test extras](../pyproject.toml) installed:

```sh
python -m pytest -q tests/test_appearance.py tests/test_components.py
python -m pytest -q tests/test_tracker.py tests/test_config.py tests/test_geometry.py
python -m pytest -q tests/test_polygons.py tests/test_polygon_sequences.py
```

1. **Derivative regression:** `test_exact_system_matches_residual_derivative` compares the full matrix with `torch.func.jacfwd` at a match and away from it, plus a finite-difference direction. At a match `r = 0`, so `A.T @ r` alone cannot detect an incorrect matrix. `test_local_step_has_the_distance_gradient` checks the loss gradient for all 14 models. For ICLK/ESM drift inspect the template policy and row order; for IALK/NCC inspect the contrast ratio; for inference-only failures inspect `_forward_ad`.
2. **Latency regression:** follow the [timing procedure](2026-12-16-233553-port-design-and-performance.md#how-to-investigate-beyond-this-document). Use two warm-up and six timed passes on both devices. Keep ICLK/SSD as the precomputed control. For adaptive runs use the [192-frame octagon](../examples/polygon.mp4), `OCTAGON` and `motion(i)` from the [renderer](../examples/make_polygon_stress.py), in grayscale and RGB. The earlier 180-frame badge used different inputs.
3. **If more speed is needed:** capture a fresh trace of warmed `Tracker.update` calls with NVTX ranges. Compare host gaps, kernel times and small transfers against unprofiled median/p95. The sampler still constructs bounds, sizes and offsets on demand. Measure those costs and the small rank-check transfer before considering caches or a different solve. Preserve near-rank-deficiency detection, gradients, bounds, adaptive stopping and rollback. Measure many-target throughput separately if that becomes the workload.
