"""Import a single MTF tracker, without applying the C++ global defaults."""

import re
import warnings
from pathlib import Path

from ..tracker import _APPEARANCE, _SOLVERS, _WARPS


class MTFConfigWarning(UserWarning):
    """The imported preset cannot reproduce all the requested MTF settings."""


_FILES = ("mtf.cfg", "modules.cfg", "feat.cfg", "examples.cfg", "sigma.cfg")
# The one-argument getTracker() in MTF/include/mtf/mtf.h is a separate factory.
_THIRD_PARTY = {
    "cmt", "cv3", "dft", "dsst", "frg", "goturn", "gtrn", "kcf", "mil", "pfsl3",
    "rct", "rsst", "strk", "tld", "visp", "vp", "vptt", "xv", "xv1", "xv1r", "xv1s",
    "xv1p", "xv2", "xv2p", "xv3", "xv3p", "xv4", "xv4p", "xv6", "xv6p", "xvc", "xve",
    "xvg", "xvgl",
}

# MTF names its RGB variants separately. Tracker gets the channel count from the frame.
_APPEARANCE_ALIASES = {
    alias: name
    for name in ("ssd", "sad", "ncc", "zncc", "scv", "rscv", "lscv",
                 "ssim", "spss", "mi", "ccre", "riu", "pca")
    for alias in (f"mc{name}", f"{name}3")
}
_COMPONENTS = {
    "mtf_am": ("appearance", _APPEARANCE, _APPEARANCE_ALIASES),
    "mtf_sm": ("solver", _SOLVERS, {"fa": "falk", "ia": "ialk", "fc": "fclk", "ic": "iclk"}),
    "mtf_ssm": ("warp", _WARPS, {
        "2": "translation", "trans": "translation",
        "3": "isometry", "iso": "isometry",
        "3s": "ist",
        "4": "similitude", "sim": "similitude",
        "4s": "ast",
        "5": "asrt",
        "6": "affine", "aff": "affine",
        "8": "homography", "hom": "homography",
    }),
}
_INTEGERS = {"max_iters", "mtf_res", "resx", "resy"}
_NORMALIZED = {
    "homography": "hom_normalized_init", "affine": "aff_normalized_init",
    "similitude": "sim_normalized_init", "asrt": "asrt_normalized_init",
}

# Only check options belonging to the selected components. A number/string is
# a compatible fixed setting; None denotes an option we cannot translate.
_ESM = {
    "esm_jac_type": 0, "esm_hess_type": 3, "esm_chained_warp": 1,
    "esm_spi_enable": 0, "spi_type": 0,
}
_SCV = {
    "scv_n_bins": None, "scv_preseed": 0, "scv_weighted_mapping": 0, "scv_mapped_gradient": 0,
}
_MI = {"mi_n_bins": None, "mi_pre_seed": None, "mi_pou": 1}
_MODULE_OPTIONS = {
    "falk": {"fa_hess_type": 1},
    "ialk": {"ia_hess_type": 1},
    "fclk": {"fc_hess_type": 1, "fc_chained_warp": 1},
    "iclk": {"ic_hess_type": 0, "ic_chained_warp": 1, "ic_update_ssm": 0},
    "esm": _ESM,
    "lmes": {
        **_ESM,
        "grid_sm": "cv", "grid_res": 10, "grid_patch_size": 25, "grid_pyramid_levels": 2,
        "grid_fb_err_thresh": 2, "grid_min_eig_thresh": 1e-4, "grid_use_min_eig_vals": 0,
        "grid_rgb_input": 0, "grid_patch_centroid_inside": 1, "grid_reset_at_each_frame": 1,
        "est_method": 1, "est_n_model_pts": 4, "est_max_iters": 10000, "est_confidence": .995,
        "est_use_boost_rng": 0, "est_max_subset_attempts": None, "est_refine": 1,
        "est_lm_max_iters": 10, "rkl_enable_spi": 0, "rkl_enable_feedback": 1,
        "rkl_failure_detection": 0,
    },
    "ncc": {"ncc_fast_hess": 0},
    "scv": {**_SCV, "scv_hist_type": 0},
    "rscv": {**_SCV, "scv_use_bspl": 0},
    "mi": _MI,
    "kld": _MI,  # MTF's getAMParams shares MI's histogram settings with KLD.
    "ccre": {"ccre_n_bins": None, "ccre_pre_seed": None, "ccre_pou": 1, "ccre_symmetrical_grad": 0},
    "ssim": {"ssim_k1": None, "ssim_k2": None, "ssim_pix_proc_type": 0},
    "spss": {"spss_k": None},
}
_GENERAL = {
    "epsilon": None, "grad_eps": None, "leven_marq": 0, "sec_ord_hess": 0,
    "enable_learning": 0, "res_from_size": 0, "reset_template": 0, "n_trackers": 1,
    "uchar_input": 0, "pre_proc_hist_eq": 0, "img_resize_factor": 1, "pix_mapper": "0",
    "dist_from_likelihood": 0,
}
_KNOWN = (
    _INTEGERS | _COMPONENTS.keys() | _GENERAL.keys() | set(_NORMALIZED.values())
    | {"mtf_ilm", "pre_proc_type"}
    | {key for options in _MODULE_OPTIONS.values() for key in options}
)

# Runner, display, dataset and example settings; tuning for unused modules
# and for features already diagnosed by their parent switch (e.g. leven_marq).
_IGNORED = {
    "pipeline", "debug_mode", "enable_nt", "mtf_visualize", "actor_id", "invert_seq",
    "img_source", "input_buffer_size", "db_root_path", "root_path", "frame_gap",
    "init_frame_id", "start_frame_id", "end_frame_id", "track_single_obj", "patch_size",
    "pause_after_frame", "line_thickness", "sel_quad_obj", "fps_col", "err_col", "obj_cols",
    "tracker_labels", "opt_gt_ssm", "overwrite_gt", "sr_err_thresh", "vectorf",
    "ssm_sigma", "ssm_mean", "am_sigma", "am_mean", "hess_eps", "learning_rate",
    "lm_delta_init", "lm_delta_update", "esm_spi_thresh", "rkl_failure_thresh",
    "likelihood_alpha", "likelihood_beta", "ccre_n_blocks", "scv_pou", "scv_approx_dist_feat",
    "scv_affine_mapping", "scv_once_per_frame", "ssd_show_template", "fc_write_ssm_updates",
    "fc_debug_mode", "fa_write_frames", "hom_corner_based_sampling", "sim_geom_sampling",
    "sim_n_model_pts", "est_ransac_reproj_thresh", "rkl_sm", "grid_am", "grid_ssm", "grid_ilm",
    "grid_patch_res", "grid_dyn_patch_size", "grid_fb_reinit", "grid_use_tbb", "grid_use_const_grad",
}
_IGNORED_PREFIXES = tuple(prefix + "_" for prefix in (
    "seq source invalid_state read print record reinit reset show gt tracking use write "
    "extracted extraction mos py qr rec syn mex diag reg aniso bil box gauss med sobel "
    "agast boost brief brisk daisy fast freak gftt latch lucid msd mser orb sift star surf vgg "
    "casc cbh dfm feat gb hrch laff lhom lkld lscv ngf nn nnk nssd pca pf pfk pgb prl "
    "pyr rbf rg sd sl3 spi spl sum fa_show fc_show grid_show fa_patch fc_patch"
).split())


def _read(path: Path) -> dict:
    values = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            # MTF permits numeric IDs, e.g. 00:ssm_sigma, in any config file.
            key = re.sub(r"^[^a-zA-Z]+", "", fields[0])
            if not key or key.partition("_")[0].lower() in _THIRD_PARTY:
                continue
            if len(fields) < 2:
                raise ValueError(f"{path}:{line_number}: missing value for {key}")
            value = fields[1]
            if value.startswith("#"):
                continue
            if key in _INTEGERS:
                try:
                    value = int(value)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: expected integer for {key}") from exc
            values[key] = value
    return values


def _incompatible(values: dict, settings: dict) -> set[str]:
    skipped = set()
    for key in settings.keys() & values.keys():
        fixed = settings[key]
        value = values[key]
        if key == "grid_sm" and value.lower() in _THIRD_PARTY:
            continue
        if isinstance(fixed, (int, float)):
            try:
                value = float(value)
            except ValueError:
                pass
        if value != fixed:
            skipped.add(key)
    return skipped


def _option_warnings(values: dict, cfg: dict) -> list[str]:
    messages = []
    # C++ epsilon measures squared corner motion; grad_eps can vanish in float32.
    skipped = _incompatible(values, _GENERAL)
    if values.get("mtf_ilm", "0") != "0":
        skipped.add(f"mtf_ilm={values['mtf_ilm']}")
    if values.get("pre_proc_type", "0") not in {"0", "none", "-1", "raw"}:
        skipped.add("pre_proc_type")
    flag = _NORMALIZED.get(cfg.get("warp", {}).get("name"))
    if flag in values:
        if values[flag] not in ("0", "1"):
            raise ValueError(f"expected 0 or 1 for {flag}")
        if values[flag] == "1":
            skipped.add(flag)
    if skipped:
        messages.append(f"skipped incompatible MTF options: {', '.join(sorted(skipped))}")

    for family in ("solver", "appearance"):
        name = cfg.get(family, {}).get("name")
        settings = _MODULE_OPTIONS.get(name, {})
        skipped = _incompatible(values, settings)
        if skipped:
            details = []
            for key in sorted(skipped):
                fixed = settings[key]
                reason = f"fixed at {fixed}" if fixed is not None else "not imported"
                details.append(f"{key}={values[key]} ({reason})")
            messages.append(f"unsupported {name} settings: {', '.join(details)}")

    unknown = sorted(key for key in values.keys() - _KNOWN - _IGNORED
                     if not key.startswith(_IGNORED_PREFIXES)
                     and not key.endswith(("_pt_based_sampling", "_likelihood_alpha")))
    if unknown:
        messages.append(f"unrecognized MTF options: {', '.join(unknown)}")
    return messages


def load_mtf_config(path: str | Path, *, _stacklevel: int = 2) -> dict:
    """Import a .cfg or Config directory as a possibly partial Tracker preset.

    Omit unsupported native selections and settings, emitting one MTFConfigWarning
    after overrides. Tracker uses its own defaults for omitted components.
    Third-party trackers and their configuration are ignored without warning.
    """
    path = Path(path)
    if path.is_dir():
        files = [path / name for name in _FILES if (path / name).is_file()]
        if not files and not (path / "thirdparty.cfg").is_file():
            raise FileNotFoundError(f"{path}: no MTF config files found")
    elif path.name == "thirdparty.cfg" and path.is_file():
        return {}
    elif path.name == "multi.cfg":
        raise ValueError("multi.cfg contains multiple trackers; select a single tracker config")
    else:
        files = [path]

    values = {}
    for file in files:
        values.update(_read(file))

    cfg = {}
    unsupported = []
    for key, (family, choices, aliases) in _COMPONENTS.items():
        raw = values.get(key)
        if raw is None or (key == "mtf_sm" and raw.lower() in _THIRD_PARTY):
            continue
        name = aliases.get(raw, raw)
        if name in choices:
            cfg[family] = {"name": name}
        else:
            detail = f"{key}={raw}"
            if name != raw:
                detail += f" (base model {name})"
            unsupported.append(detail)
    # Preserve max_iters-only partial presets, but don't create a nameless
    # solver when a specific search method was excluded.
    if "max_iters" in values and ("mtf_sm" not in values or "solver" in cfg):
        cfg.setdefault("solver", {})["max_iters"] = values["max_iters"]

    # MTF's postProcessParams applies this override after reading all files.
    if values.get("mtf_res", 0) > 0:
        cfg["resolution"] = [values["mtf_res"]] * 2
    elif "resx" in values or "resy" in values:
        if "resx" not in values or "resy" not in values:
            raise ValueError(f"{path}: rectangular resolution requires both resx and resy")
        cfg["resolution"] = [values["resx"], values["resy"]]

    messages = _option_warnings(values, cfg)
    if unsupported:
        messages.insert(0, "unsupported MTF components omitted (Tracker will use defaults): "
                        + ", ".join(unsupported))
    if messages:
        warnings.warn(f"{path}: {'; '.join(messages)}", MTFConfigWarning, stacklevel=_stacklevel)
    return cfg
