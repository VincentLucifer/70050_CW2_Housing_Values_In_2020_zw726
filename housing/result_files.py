"""Read and write the JSON files under outputs/results/."""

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
        return {str(k): _sanitize(v) for k, v in obj.items()}  # JSON keys are strings
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]  # a tuple would not be a JSON array
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())  # then the same rules catch inf inside the array
    if isinstance(obj, np.integer):
        return int(obj)  # json.dump rejects a NumPy integer
    if isinstance(obj, np.floating):
        obj = float(obj)  # fall through, so inf and NaN are handled with Python floats
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None  # strict JSON has no NaN or Infinity
        return obj
    return obj  # str, bool, and None are already valid JSON
