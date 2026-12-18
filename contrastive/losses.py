#!/usr/bin/env python
"""SupCon and Rank-N-Contrast, vectorised, plus slow reference implementations.

Both losses take a stack of L2-normalised projections and per-row metadata, and
both use ONE code path whether there is 1 view per row or 2. The view count only
changes how many rows are in the stack:

    1 view  ->  M = n     rows, stack = [x_1 .. x_n]
    2 views ->  M = 2n    rows, stack = [v1_1 .. v1_n, v2_1 .. v2_n]

Self-pairs are excluded in both cases by masking the diagonal of the M x M
similarity matrix, and nothing else. With 1 view that means "every other row";
with 2 views the other view of the same row stays in, which is what SupCon and
RnC both want. The caller tiles `labels` / `target` to match the stack.

The slow `*_slow` functions are literal transcriptions of the formulas with
Python loops. They exist so `run_smoke.py` can check the vectorised versions on
a tiny hand-made batch. They are not used in the experiment.
"""
from __future__ import annotations

import torch

NEG_INF = float("-inf")


def _check_stack(proj, meta, name):
    if proj.dim() != 2:
        raise ValueError(f"proj must be (M, d), got {tuple(proj.shape)}")
    if meta.shape[0] != proj.shape[0]:
        raise ValueError(
            f"{name} has {meta.shape[0]} entries but proj has {proj.shape[0]} rows; "
            "tile the per-row metadata once per view"
        )
    if proj.shape[0] < 2:
        raise ValueError("need at least 2 rows in the stack")


# --------------------------------------------------------------------------
# SupCon (Khosla et al. 2020)
# --------------------------------------------------------------------------

def supcon_loss(proj, labels, tau):
    """Supervised contrastive loss on the preterm label.

        L = mean_i  -1/|P(i)| sum_{p in P(i)} log  exp(s_ip/tau)
                                                  --------------------
                                                  sum_{a != i} exp(s_ia/tau)

    P(i) = {j != i : label_j == label_i}. `proj` must already be L2-normalised,
    so s = proj @ proj.T is cosine similarity. Anchors with no positive in the
    batch contribute nothing (they have no defined loss); with 43/92 rows and
    full-batch training that never happens, but the guard keeps a tiny inner
    fold from producing a NaN.
    """
    _check_stack(proj, labels, "labels")
    M = proj.shape[0]
    device = proj.device

    logits = (proj @ proj.T) / float(tau)
    eye = torch.eye(M, dtype=torch.bool, device=device)

    # Stabilise: subtract the largest off-diagonal logit per row. Detached, so
    # it shifts numerator and denominator alike and changes no gradient.
    row_max = logits.masked_fill(eye, NEG_INF).max(dim=1, keepdim=True).values.detach()
    logits = logits - row_max

    # log sum_{a != i} exp(s_ia/tau)
    log_denom = torch.logsumexp(logits.masked_fill(eye, NEG_INF), dim=1, keepdim=True)
    log_prob = logits - log_denom

    pos = (labels.view(-1, 1) == labels.view(1, -1)) & (~eye)
    n_pos = pos.sum(dim=1)
    valid = n_pos > 0
    if not bool(valid.any()):
        return proj.sum() * 0.0

    per_anchor = -(log_prob * pos).sum(dim=1) / n_pos.clamp(min=1)
    return per_anchor[valid].mean()


def supcon_loss_slow(proj, labels, tau):
    """Literal loop transcription of `supcon_loss`, for the unit test."""
    import math
    M = proj.shape[0]
    sim = [[float(torch.dot(proj[i], proj[j])) for j in range(M)] for i in range(M)]
    total, n_anchor = 0.0, 0
    for i in range(M):
        pos = [j for j in range(M) if j != i and int(labels[j]) == int(labels[i])]
        if not pos:
            continue
        denom = sum(math.exp(sim[i][a] / tau) for a in range(M) if a != i)
        s = 0.0
        for p in pos:
            s += -math.log(math.exp(sim[i][p] / tau) / denom)
        total += s / len(pos)
        n_anchor += 1
    return total / n_anchor if n_anchor else 0.0


# --------------------------------------------------------------------------
# Rank-N-Contrast (Zha et al., NeurIPS 2023)
# --------------------------------------------------------------------------

def rnc_loss(proj, target, tau, chunk=64):
    """Rank-N-Contrast on gestational age.

        loss_ij = -log  exp(s_ij/tau) / sum_{k in S_ij} exp(s_ik/tau)
        S_ij    = {k != i : |y_i - y_k| >= |y_i - y_j|}

    averaged over every valid (i, j), j != i. j itself is always in S_ij, so the
    denominator is never empty.

    Vectorised over a 3-D (i, j, k) mask. M is at most 2 * 108 = 216 here, so
    the full tensor is ~10M booleans; `chunk` splits the anchors anyway to keep
    the peak allocation small and predictable.
    """
    _check_stack(proj, target, "target")
    M = proj.shape[0]
    device = proj.device
    y = target.view(-1).to(proj.dtype)

    logits = (proj @ proj.T) / float(tau)                 # (M, M)
    dist = (y.view(-1, 1) - y.view(1, -1)).abs()          # (M, M)
    eye = torch.eye(M, dtype=torch.bool, device=device)

    total = proj.sum() * 0.0
    count = 0
    for start in range(0, M, chunk):
        stop = min(start + chunk, M)
        d_i = dist[start:stop]                            # (B, M)
        l_i = logits[start:stop]                          # (B, M)
        eye_i = eye[start:stop]                           # (B, M)

        # keep[b, j, k] = |y_i - y_k| >= |y_i - y_j|  and  k != i
        keep = d_i.unsqueeze(1) >= d_i.unsqueeze(2)       # (B, M_j, M_k)
        keep = keep & (~eye_i).unsqueeze(1)

        masked = l_i.unsqueeze(1).expand(-1, M, -1).masked_fill(~keep, NEG_INF)
        log_denom = torch.logsumexp(masked, dim=2)        # (B, M_j)

        loss_ij = -(l_i - log_denom)                      # (B, M_j)
        valid = ~eye_i
        total = total + loss_ij[valid].sum()
        count += int(valid.sum())

    if count == 0:
        return proj.sum() * 0.0
    return total / count


def rnc_loss_slow(proj, target, tau):
    """Literal loop transcription of `rnc_loss`, for the unit test."""
    import math
    M = proj.shape[0]
    sim = [[float(torch.dot(proj[i], proj[j])) for j in range(M)] for i in range(M)]
    y = [float(v) for v in target.view(-1)]
    total, count = 0.0, 0
    for i in range(M):
        for j in range(M):
            if j == i:
                continue
            dij = abs(y[i] - y[j])
            S = [k for k in range(M) if k != i and abs(y[i] - y[k]) >= dij]
            denom = sum(math.exp(sim[i][k] / tau) for k in S)
            total += -math.log(math.exp(sim[i][j] / tau) / denom)
            count += 1
    return total / count if count else 0.0


LOSSES = {"supcon": supcon_loss, "rnc": rnc_loss}
LOSSES_SLOW = {"supcon": supcon_loss_slow, "rnc": rnc_loss_slow}
