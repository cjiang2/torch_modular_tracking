"""Selective import of the original MTF text files, without C++ global defaults."""

import warnings
from pathlib import Path


_FILES = ("mtf.cfg", "modules.cfg", "feat.cfg", "examples.cfg", "sigma.cfg", "thirdparty.cfg")
_ALIASES = {
    "am": {},
    "sm": {"fa": "falk", "ia": "ialk", "fc": "fclk", "ic": "iclk"},
    "ssm": {
        "2": "translation", "trans": "translation",
        "3": "isometry", "iso": "isometry",
        "3s": "ist",
        "4": "similitude", "sim": "similitude",
        "4s": "ast",
        "5": "asrt",
        "6": "affine", "aff": "affine",
        "8": "homography", "hom": "homography",
    },
}
_INTEGERS = {"max_iters", "mtf_res", "resx", "resy"}
_UNSUPPORTED = {"mtf_ilm", "leven_marq", "sec_ord_hess", "enable_learning", "res_from_size"}
_NORMALIZED = {
    "homography": "hom_normalized_init", "affine": "aff_normalized_init",
    "similitude": "sim_normalized_init", "asrt": "asrt_normalized_init",
}


def _read(path: Path) -> dict:
    values = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            key = fields[0]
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


def load_mtf_cfg(path: str | Path) -> dict:
    """Read a single .cfg or a Config directory. The result may be a partial preset."""
    path = Path(path)
    if path.is_dir():
        files = [path / name for name in _FILES if (path / name).is_file()]
        if not files:
            raise FileNotFoundError(f"{path}: no MTF config files found")
    elif path.name == "multi.cfg":
        raise ValueError("multi.cfg contains multiple trackers; select a single tracker config")
    else:
        files = [path]

    values = {}
    for file in files:
        values.update(_read(file))

    cfg = {}
    for family, key in (("am", "appearance"), ("sm", "solver"), ("ssm", "warp")):
        aliases = _ALIASES[family]
        name = values.get(f"mtf_{family}")
        if name:
            cfg[key] = {"name": aliases.get(name, name)}
    if "max_iters" in values:
        cfg.setdefault("solver", {})["max_iters"] = values["max_iters"]

    # MTF's postProcessParams applies this override after reading all files.
    if values.get("mtf_res", 0) > 0:
        cfg["resolution"] = [values["mtf_res"]] * 2
    elif "resx" in values or "resy" in values:
        if "resx" not in values or "resy" not in values:
            raise ValueError(f"{path}: rectangular resolution requires both resx and resy")
        cfg["resolution"] = [values["resx"], values["resy"]]

    # C++ epsilon measures squared corner motion; grad_eps can vanish in float32.
    skipped = {"epsilon", "grad_eps"}.intersection(values)
    skipped.update(key for key in _UNSUPPORTED if values.get(key, "0") != "0")
    flag = _NORMALIZED.get(cfg.get("warp", {}).get("name"))
    if flag in values:
        if values[flag] not in ("0", "1"):
            raise ValueError(f"expected 0 or 1 for {flag}")
        if values[flag] == "1":
            skipped.add(flag)
    if skipped:
        warnings.warn(f"{path}: skipped incompatible MTF options: {', '.join(sorted(skipped))}",
                      stacklevel=2)
    return cfg
