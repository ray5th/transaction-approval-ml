"""YAML config loader with environment variable interpolation."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml

_ENV_RE = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _interpolate(value: str) -> str:
    def _replace(m: re.Match) -> str:
        var, default = m.group(1), m.group(2) or ""
        return os.environ.get(var, default)
    return _ENV_RE.sub(_replace, value)


def _walk(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _walk(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(item) for item in obj]
    if isinstance(obj, str):
        return _interpolate(obj)
    return obj


def load_config(path: str) -> Dict[str, Any]:
    with open(Path(path)) as f:
        raw = yaml.safe_load(f)
    return _walk(raw)
