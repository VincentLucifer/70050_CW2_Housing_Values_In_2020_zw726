"""Write experiment results as JSON. NaN becomes null, which more editors can open."""

import json
import math
from pathlib import Path

import numpy as np


def save_json(path, obj):
    """Create the parent directory if needed, then write the file with a trailing newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize(obj), f, indent=2)
        f.write("\n")


def load_json(path):
    """Read a file written by save_json."""
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def _sanitize(obj):
    """Turn NumPy values into plain Python numbers. Infinities and NaNs become null."""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    return obj
