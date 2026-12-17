from pathlib import Path

import yaml

from .legacy_config import load_mtf_config


def load_config(path: str | Path) -> dict:
    """Load a YAML preset, MTF .cfg file or MTF configuration directory."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() == ".cfg":
        return load_mtf_config(path, _stacklevel=3)
    return load_yaml(path)


def load_yaml(path: str | Path) -> dict:
    """Read one YAML mapping of Tracker keyword arguments."""
    with Path(path).open(encoding="utf-8") as stream:
        try:
            cfg = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(cfg, dict) or not all(isinstance(key, str) for key in cfg):
        raise ValueError(f"{path}: expected a YAML mapping with string keys")
    return cfg
