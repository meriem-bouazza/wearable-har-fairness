"""Load config.yaml and resolve its paths relative to the repository root."""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"
PATH_KEYS = ("shared_repo_dir", "raw_data_dir", "metadata_path", "results_dir")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config and turn every path entry into an absolute Path.

    Relative paths are resolved against the folder that contains the config file,
    so scripts work no matter which directory they are started from.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    base = config_path.resolve().parent
    for key in PATH_KEYS:
        if cfg.get(key) is not None:
            cfg[key] = (base / cfg[key]).resolve()
    return cfg
