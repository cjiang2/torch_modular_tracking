# Importing an MTF tracker

`torch_modular_tracking.utils.load_mtf_config(path)` imports
one text file or merges `mtf.cfg`, `modules.cfg`, `feat.cfg`, `examples.cfg` and
`sigma.cfg` in that order. The last uncommented assignment wins. A positive
`mtf_res` overrides `resx` and `resy` after merging. `max_iters` sets the solver
iteration limit. Missing fields stay missing; a fragment can be a partial preset.

The loader emits **one `MTFConfigWarning`** per incompatible preset. It names
unsupported selections, skips incompatible options and flags unrecognized keys.
An omitted component uses `Tracker`'s default if you pass the result straight
to `Tracker(**cfg)`. An omitted search method also drops its `max_iters`.
To require a compatible preset:

```python
import warnings
from torch_modular_tracking.utils import MTFConfigWarning, load_mtf_config

with warnings.catch_warnings():
    warnings.simplefilter("error", MTFConfigWarning)
    cfg = load_mtf_config("my-tracker.cfg")
```

Third-party methods, their inline options and `thirdparty.cfg` are ignored
silently. `multi.cfg` is excluded from directory loading; loading it directly
raises `ValueError`. `n_trackers` other than 1 produces a warning.

## Native selector inventory

Checked against `MTF/include/mtf/mtf.h` at `a50d12f`, including the templated
and non-templated factories. Each spelling is listed separately. The
one-argument third-party `getTracker` factory is excluded. The
[importer](../torch_modular_tracking/utils/legacy_config.py) checks resolved
names against the [Python registries](../torch_modular_tracking/tracker.py),
so new or misspelled selections also produce a warning.

| Key | Imported MTF spellings |
|---|---|
| `mtf_sm` | `fa`/`falk`, `ia`/`ialk`, `fc`/`fclk`, `ic`/`iclk`, `esm`, `lmes` |
| `mtf_am` | `ssd`, `sad`, `ncc`, `zncc`, `scv`, `rscv`, `ssim`, `spss`, `mi`, `kld`, `ccre` |
| `mtf_am` channel aliases | `mcssd`/`ssd3`, `mcsad`/`sad3`, `mcncc`/`ncc3`, `mczncc`/`zncc3`, `mcscv`/`scv3`, `mcrscv`/`rscv3`, `mcssim`/`ssim3`, `mcspss`/`spss3`, `mcmi`/`mi3`, `mcccre`/`ccre3` |
| `mtf_ssm` | `2`/`trans`, `3`/`iso`, `3s`/`ist`, `4`/`sim`, `4s`/`ast`, `5`/`asrt`, `6`/`aff`, `8`/`hom` |
| `mtf_ilm` | `0` (disabled) |

MTF's `mc` prefix and `3` suffix select the same base appearance. For example,
`mcncc`, `ncc3` and `ncc` all load as `ncc` and share its option checks.
The frame tensor determines whether tracking uses grayscale or RGB.

| Unsupported selection | Spellings |
|---|---|
| LM variants, additive ESM and steepest descent | `fal`, `falm`, `ial`, `ialm`, `fcl`, `fclm`, `icl`, `iclm`, `esl`, `eslm`, `ael`, `aelm`, `aesm`, `fcsd` |
| Particle filters and cascades | `pf`, `pf100`, `pf250`, `pf500`, `pf1k`, `pf2k`, `pf5k`, `pfes`, `pffc`, `pfic`, `pfk`, `pfkes`, `pfkfc`, `pfkic`, `pfrk` |
| Nearest-neighbor searches and cascades | `nn`, `nn1k`, `nn2k`, `nn5k`, `nn10k`, `nn100k`, `nnes`, `nnfc`, `nnic`, `nnk`, `nnkes`, `nnkfc`, `nnkic`, `nnrk`, `gnn`, `fgnn`, `kdt`, `nnkdt`, `kmn`, `nnkmn` |
| Other composite searches | `casc`, `casm`, `hrch`, `prl`, `prls`, `prlt`, `prsm`, `pyr`, `pyrs`, `pyrt`, `pysm` |
| Grid, feature and other searches | `grid`, `gres`, `grfc`, `gric`, `rkl`, `rklt`, `lms`, `ransac`, `rnsc`, `feat`, `line`, `regnet` |
| Appearance models and their aliases | `nssd`, `lscv`/`mclscv`/`lscv3`, `lrsc`, `lrscv`, `lkld`, `ngf`, `riu`/`mcriu`/`riu3`, `pca`/`mcpca`/`pca3`, `dfm`, `sum` |
| Alternative warp parameterizations and splines | `laff`/`l6`, `lhom`/`l8`, `cbh`/`c8`, `sl3`, `spl`/`spline` |
| Illumination models | `gb`, `pgb`, `rbf` |

`lmes` selects an LMedS grid
estimate followed by ESM. `leven_marq 1` requests damping, which is skipped
with a warning while keeping the selected solver.

## Which settings cause warnings?

- `epsilon` uses squared corner motion in MTF; Python uses RMS sample motion
  in pixels. `grad_eps` cannot change Python's one-pixel gradient offset.
- Active preprocessing, automatic resolution, normalized warp initialization,
  template learning/reset, second-order Hessians and pixel mapping are not
  translated. Apply preprocessing to the frames before tracking.
- Only the selected solver and appearance are checked. Incompatible Jacobian,
  Hessian, selective pixel integration, LMES grid/estimator and appearance
  settings are reported with the requested value. Fixed settings that already
  agree are quiet. For example, LMES uses `grid_res=10` and `grid_patch_size=25`.
- C++ example, capture, display and output options, stochastic sampling tables,
  inactive modules and tuning under an unsupported switch are quiet. For
  example, the warning names `leven_marq` rather than each damping coefficient.

When updating compatibility, check `MTF/Config/include/mtf/Config/parameters.h`
for parsing and `mtf.h` for which module actually consumes an option. Run
`python -m pytest -q tests/test_config.py` with the optional checkout present
to check the full shipped directory as well as standalone presets.
