#!/usr/bin/env python
"""The shared encoder, the projection head, SCARF-style corruption, training.

Architecture is the same for every design (D1, D2, D3) and every loss:

    encoder     23 -> 32 -> 16, ReLU                 (the 16-d embedding)
    projection  16 -> 8, then L2-normalise           (only the loss sees this)

Downstream models always read the 16-d embedding, never the 8-d projection.

Optimisation: Adam, lr 1e-3, weight decay 1e-4, full batch (the whole training
set is one batch), `epochs` chosen in the inner loop from {100, 300}.

Note on the ReLU: the spec writes "23 -> 32 -> 16 (ReLU)", so the activation is
applied at both layers and the embedding is non-negative. That is what SCARF
does too. It does mean a dead unit shows up as an exactly-zero embedding
dimension, which the collapse diagnostic will count -- that is a real property
of this architecture, not a bug, and `EMBED_ACTIVATION` below is the one line to
change if you want to check the alternative.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .losses import LOSSES

HIDDEN_DIM = 32
EMBED_DIM = 16
PROJ_DIM = 8
EMBED_ACTIVATION = "relu"     # "relu" (as specified) or "none"

LR = 1e-3
WEIGHT_DECAY = 1e-4

# "pick a random fraction c of features": bernoulli(c) per feature per row is
# SCARF's own rule; fixed_k picks exactly round(c*d) features without
# replacement. bernoulli is the default; fixed_k is here so the choice is
# visible and testable rather than buried.
CORRUPT_MODE = "bernoulli"


class Encoder(nn.Module):
    """23 -> 32 -> 16 (ReLU) encoder with a 16 -> 8 L2-normalised projection."""

    def __init__(self, in_dim, hidden_dim=HIDDEN_DIM, embed_dim=EMBED_DIM,
                 proj_dim=PROJ_DIM, embed_activation=EMBED_ACTIVATION):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                  nn.Linear(hidden_dim, embed_dim)]
        if embed_activation == "relu":
            layers.append(nn.ReLU())
        elif embed_activation != "none":
            raise ValueError(f"unknown embed_activation {embed_activation!r}")
        self.backbone = nn.Sequential(*layers)
        self.projection = nn.Linear(embed_dim, proj_dim)
        self.embed_dim = embed_dim

    def forward(self, x):
        """Returns (embedding, L2-normalised projection)."""
        h = self.backbone(x)
        p = self.projection(h)
        p = nn.functional.normalize(p, p=2.0, dim=1)
        return h, p

    def embed(self, x):
        return self.backbone(x)


# --------------------------------------------------------------------------
# SCARF-style corruption
# --------------------------------------------------------------------------

def corrupt(X, c, rng, mode=CORRUPT_MODE, pool=None):
    """One corrupted view of `X`.

    A random fraction `c` of each row's features is replaced by a value drawn
    from that feature's column in `pool` (the current training set; defaults to
    `X` itself). Draws are independent per (row, feature), which is the SCARF
    marginal-resampling rule.
    """
    X = np.asarray(X, dtype=np.float64)
    pool = X if pool is None else np.asarray(pool, dtype=np.float64)
    n, d = X.shape
    n_pool = pool.shape[0]

    if mode == "bernoulli":
        mask = rng.random((n, d)) < float(c)
    elif mode == "fixed_k":
        k = max(1, int(round(float(c) * d)))
        mask = np.zeros((n, d), dtype=bool)
        for i in range(n):
            mask[i, rng.choice(d, size=k, replace=False)] = True
    else:
        raise ValueError(f"unknown corrupt mode {mode!r}")

    donors = rng.integers(0, n_pool, size=(n, d))
    replacement = pool[donors, np.arange(d)[None, :]]
    return np.where(mask, replacement, X)


def make_views(X, augment, c, rng, mode=CORRUPT_MODE):
    """The one place the 1-view / 2-view difference is decided.

    augment=True  -> two independently corrupted views.
    augment=False -> a single view: the original standardised features.
    """
    if augment:
        return [corrupt(X, c, rng, mode=mode, pool=X),
                corrupt(X, c, rng, mode=mode, pool=X)]
    return [np.asarray(X, dtype=np.float64)]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train_encoder(X, meta, loss_kind, tau, epochs, augment, c, seed,
                  corrupt_mode=CORRUPT_MODE, device="cpu",
                  record_loss=False, embed_activation=EMBED_ACTIVATION):
    """Fit one encoder on `X` only.

    Parameters
    ----------
    X : (n, 23) standardised training features. Nothing else is ever passed in,
        which is what keeps the encoder from seeing a test row.
    meta : per-row target for the loss -- the preterm label for SupCon, the
        gestational age for RnC. Tiled once per view internally.
    loss_kind : "supcon" or "rnc".
    c : corruption fraction; ignored when augment is False.

    Returns (encoder, loss_history). The encoder is returned in eval mode.
    """
    if loss_kind not in LOSSES:
        raise ValueError(f"unknown loss {loss_kind!r}")
    X = np.asarray(X, dtype=np.float64)
    meta = np.asarray(meta)
    if len(X) < 2:
        raise ValueError(f"need >= 2 training rows to train an encoder, got {len(X)}")

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    model = Encoder(X.shape[1], embed_activation=embed_activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = LOSSES[loss_kind]

    meta_t = torch.as_tensor(meta, device=device)
    history = []
    model.train()
    for _ in range(int(epochs)):
        views = make_views(X, augment, c, rng, mode=corrupt_mode)
        # One stack, views concatenated; metadata tiled to match. This is the
        # single code path the spec asks for -- len(views) is the only thing
        # that differs between augment on and off.
        batch = torch.as_tensor(np.concatenate(views, axis=0),
                                dtype=torch.float32, device=device)
        tiled = meta_t.repeat(len(views))
        if loss_kind == "rnc":
            tiled = tiled.to(torch.float32)

        opt.zero_grad(set_to_none=True)
        _, proj = model(batch)
        loss = loss_fn(proj, tiled, tau)
        loss.backward()
        opt.step()
        if record_loss:
            history.append(float(loss.detach()))

    model.eval()
    return model, history


@torch.no_grad()
def embed(model, X, device="cpu"):
    """16-d embeddings as a float64 numpy array."""
    model.eval()
    t = torch.as_tensor(np.asarray(X, dtype=np.float64),
                        dtype=torch.float32, device=device)
    return model.embed(t).cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------
# Collapse diagnostics
# --------------------------------------------------------------------------

def collapse_stats(Z, near_zero_abs=1e-3, near_zero_rel=0.01, var_target=0.95):
    """Per-dimension spread and PCA concentration of an embedding matrix.

    Returns a dict. `flag_dominant` is True when 1-2 principal components
    already carry `var_target` of the variance, i.e. the 16-d embedding is
    effectively 1-2 dimensional.
    """
    Z = np.asarray(Z, dtype=np.float64)
    std = Z.std(axis=0, ddof=0)
    mx = float(std.max()) if std.size else 0.0

    Zc = Z - Z.mean(axis=0, keepdims=True)
    n = max(Zc.shape[0] - 1, 1)
    try:
        sv = np.linalg.svd(Zc, compute_uv=False)
    except np.linalg.LinAlgError:
        sv = np.zeros(min(Zc.shape))
    var = (sv ** 2) / n
    tot = float(var.sum())
    if tot <= 0:
        n_comp = 0
        ratio = np.zeros_like(var)
    else:
        ratio = var / tot
        n_comp = int(np.searchsorted(np.cumsum(ratio), var_target) + 1)

    return {
        "embed_dim": int(Z.shape[1]),
        "n_rows": int(Z.shape[0]),
        "std_min": float(std.min()) if std.size else 0.0,
        "std_median": float(np.median(std)) if std.size else 0.0,
        "std_max": mx,
        "std_mean": float(std.mean()) if std.size else 0.0,
        "n_dims_std_below_abs": int((std < near_zero_abs).sum()),
        "n_dims_std_below_rel": int((std < near_zero_rel * mx).sum()) if mx > 0 else int(std.size),
        "n_pca_components_95": n_comp,
        "pc1_var_ratio": float(ratio[0]) if ratio.size else 0.0,
        "pc2_var_ratio": float(ratio[1]) if ratio.size > 1 else 0.0,
        "flag_dominant": bool(0 < n_comp <= 2),
    }
