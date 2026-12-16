from pathlib import Path

import yaml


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
