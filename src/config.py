"""Load the single YAML config. All parameters flow from here — no magic numbers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Repo root = two levels up from this file (src/config.py -> repo/).
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read config.yaml into a dict.

    Parameters
    ----------
    path: location of the YAML file (defaults to repo-root config.yaml).
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
