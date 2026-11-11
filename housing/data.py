"""Load the three housing tables, then standardise and build position codes.

The training file already has a fold column, 100 rows each. This module does not reshuffle them.
Standard deviations divide by n, matching mlp_1990.json. torch.std divides by n-1 by default, so it will not match that file.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

PATH_1990 = DATA_DIR / "housing_1990.csv"
PATH_TRAIN = DATA_DIR / "housing_2020_train.csv"
PATH_TEST = DATA_DIR / "housing_2020_test.csv"
PATH_MLP = DATA_DIR / "mlp_1990.pt"
PATH_META = DATA_DIR / "mlp_1990.json"

FEATURES = [
    "median_income",
    "population",
    "households",
    "housing_age",
    "latitude",
    "longitude",
]
TARGET = "median_house_value"

# 16 wavelengths, log-spaced from 2 km to 1000 km, endpoints included.
WAVELENGTHS_KM = np.logspace(np.log10(2.0), np.log10(1000.0), 16)
# 32 frequencies, log-spaced from 0.5 to 32, for the price encoding in Task 2C.
PRICE_FREQS = np.logspace(np.log10(0.5), np.log10(32.0), 32)


def load_1990():
    """All 20,640 records from 1990. Task 2 attends over this whole table."""
    return _load(PATH_1990)


def load_train():
    """The 500 training rows from 2020. Also checks that each fold has 100 rows."""
    df = _load(PATH_TRAIN)
    counts = df["fold"].value_counts().sort_index()
    expected = list(range(5))
    if list(counts.index) != expected or not (counts.to_numpy() == 100).all():
        raise RuntimeError(f"unexpected fold counts: {counts.to_dict()}")
    return df


def load_test():
    """The 2020 test set. Read only for the Task 1A.5 and Task 2D evaluations."""
    return _load(PATH_TEST)


def load_1990_stats():
    """Means and standard deviations stored with the 1990 network. The frozen MLP has to use these."""
    with PATH_META.open(encoding="utf-8") as f:
        meta = json.load(f)
    mu = np.array([item["mean"] for item in meta["inputs"]], dtype=np.float64)
    sigma = np.array([item["std"] for item in meta["inputs"]], dtype=np.float64)
    names = [item["name"] for item in meta["inputs"]]
    if names != FEATURES:
        raise RuntimeError(f"1990 feature order is {names}")
    mu_y = float(meta["price"]["mean"])
    sigma_y = float(meta["price"]["std"])
    return meta, mu, sigma, mu_y, sigma_y


def fit_stats(df):
    """Mean and standard deviation of the current training split: 400 rows in cross-validation, 500 for the final model."""
    x = df[FEATURES].to_numpy(dtype=np.float64)
    y = df[TARGET].to_numpy(dtype=np.float64)
    mu_x = x.mean(axis=0)
    sigma_x = x.std(axis=0, ddof=0)
    sigma_x = np.where(sigma_x == 0.0, 1.0, sigma_x)
    mu_y = float(y.mean())
    sigma_y = float(y.std(ddof=0))
    if sigma_y == 0.0:
        sigma_y = 1.0
    return mu_x, sigma_x, mu_y, sigma_y


def standardize(x, mu, sigma):
    """(x - mean) / std. Computed in float64, then cast to float32 for the network."""
    x = np.asarray(x, dtype=np.float64)
    return ((x - mu) / sigma).astype(np.float32)


def iter_folds(df):
    """Split on the given fold column. Yields the fold id, the training frame, and the validation frame."""
    for fold in range(5):
        val_df = df[df["fold"] == fold].reset_index(drop=True)
        train_df = df[df["fold"] != fold].reset_index(drop=True)
        yield fold, train_df, val_df


def encode_latlon(latitude, longitude):
    """Convert latitude and longitude to kilometres, then apply the Fourier features. The phase is computed in float64 so the short wavelengths stay accurate."""
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    u = 111.32 * np.cos(np.deg2rad(37.0)) * lon
    v = 110.57 * lat
    omega = 2.0 * np.pi / WAVELENGTHS_KM
    phi = np.concatenate(
        [_interleave_sin_cos(u[:, None] * omega[None, :]),
         _interleave_sin_cos(v[:, None] * omega[None, :])],
        axis=1,
    )
    return phi.astype(np.float32)


def encode_price(y_unit):
    """Task 2C: Fourier features of a price already scaled to [0, 1]. The result has 64 dimensions."""
    y = np.asarray(y_unit, dtype=np.float64)
    angles = 2.0 * np.pi * y[:, None] * PRICE_FREQS[None, :]
    return _interleave_sin_cos(angles).astype(np.float32)


def _interleave_sin_cos(angles):
    """Interleave sin and cos, in that order, as written in the spec."""
    out = np.empty((angles.shape[0], angles.shape[1] * 2), dtype=np.float64)
    out[:, 0::2] = np.sin(angles)
    out[:, 1::2] = np.cos(angles)
    return out


def _load(path):
    """Read one csv. Stop if a feature column or the price column is missing."""
    df = pd.read_csv(path)
    missing = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise RuntimeError(f"{path.name} is missing {missing}")
    return df
