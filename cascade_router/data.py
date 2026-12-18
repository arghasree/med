"""Split loading. Every loader returns {X_train, y_train, X_val, y_val, X_test, y_test} (float32, y in days)."""
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")


def make_synthetic(n=1500, d_in=10, seed=0):
    """Two GA regimes with different feature relations, so specialised heads have something to find."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d_in)).astype(np.float32)
    regime = X[:, 1] > 0.6
    y_term = 272 + 8 * np.tanh(X[:, 0]) + 3 * X[:, 2]
    y_pre = 235 + 15 * np.tanh(X[:, 3]) - 5 * X[:, 0]
    y = (np.where(regime, y_pre, y_term) + rng.normal(0, 4, n)).astype(np.float32)
    idx = rng.permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    parts = {"train": idx[:a], "val": idx[a:b], "test": idx[b:]}
    return {f"{v}_{s}": (X if v == "X" else y)[i] for s, i in parts.items() for v in ("X", "y")}


def load_splits(cfg):
    if cfg.data == "synthetic":
        return make_synthetic()
    p = Path(cfg.data)
    if p.suffix == ".npz":
        z = np.load(p)
        missing = [k for k in KEYS if k not in z]
        if missing:
            raise KeyError(f"{p} is missing {missing}")
        # data_preprocess.py stores y_* min-max scaled and y_*_days in days; the router needs days
        return {k: z[f"{k}_days" if k.startswith("y_") and f"{k}_days" in z else k].astype(np.float32)
                for k in KEYS}
    if p.suffix == ".csv":
        df = pd.read_csv(p)
        feats = [c.strip() for c in cfg.feature_cols.split(",") if c.strip()]
        if not feats:
            feats = [c for c in df.select_dtypes("number").columns if c not in (cfg.target_col, cfg.split_col)]
        out = {}
        for s in ("train", "val", "test"):
            d = df[df[cfg.split_col] == s]
            out[f"X_{s}"] = d[feats].to_numpy(np.float32)
            out[f"y_{s}"] = d[cfg.target_col].to_numpy(np.float32)
        return out
    raise ValueError(f"--data must be 'synthetic', a .npz or a .csv, got {cfg.data!r}")
