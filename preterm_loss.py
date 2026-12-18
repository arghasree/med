#!/usr/bin/env python
"""Severity x direction weighted loss for the gestational-age regressor.

Implements section 6 of preterm_weighted_loss.md:

    L_w = (1 / sum_i w_i) * sum_i w_i * (a * r_i^+ + b * r_i^-)

    w_i = 1 + (omega - 1) * sigmoid((tau - y_i) / s)      severity, from y only
    r_i = yhat_i - y_i,  r^+ = max(r, 0),  r^- = max(-r, 0)
    a + b = 2,  a >= b                                    direction

Three knobs, all interpretable, all reducing to plain MAE at their neutral
values (omega = 1, R = a/b = 1):

    omega  how much more a preterm patient's error counts        (1 = off)
    R      how much worse over-prediction is than under-         (1 = off)
    s      width in days of the preterm/term transition          (only bites when omega > 1)

tau is NOT a knob. It is 259 days, the clinical 37-week definition, and it is
the same threshold the CV folds are stratified on.

The weight is a function of the TRUE target only (doc section 2). That keeps
each w_i a per-sample constant, so the objective stays piecewise-linear and
convex in the prediction - the same optimisation problem MAE poses, only
re-weighted. Weighting by *predicted* preterm status would make the penalty
jump as a prediction crosses tau during training, and would reward parking
predictions just above the threshold.

Units: weights are computed in DAYS (so tau and s stay readable) but multiply a
residual the optimiser sees in SCALED units. Weights are unitless multipliers,
so this is consistent - see the doc's section 1.
"""
import numpy as np

try:
    import torch
except ImportError:                     # numpy-only use (baselines, plots)
    torch = None

PRETERM_TAU_DAYS = 37 * 7               # 259; clinical, fixed, never swept


# ----------------------------------------------------------------- knobs --
def ab_from_ratio(R):
    """(a, b) from the over/under ratio R = a/b, under the a + b = 2 gauge.

    Fixing a + b = 2 makes the asymmetry a pure rotation: R = 1 gives
    a = b = 1 and the term collapses to |r| exactly, so the whole objective
    reduces to nn.L1Loss. Without the gauge, changing R would also change the
    overall loss scale and silently move the early-stopping and
    ReduceLROnPlateau thresholds.
    """
    R = float(R)
    if R < 1:
        raise ValueError(f"R = a/b must be >= 1 (a >= b); got {R}")
    b = 2.0 / (1.0 + R)
    a = 2.0 - b
    return a, b


def q_from_ratio(R):
    """Quantile the objective's optimal constant sits at: q = b/(a+b) = 1/(1+R).

    R = 1 -> 0.5 (median), R = 2 -> 1/3, R = 3 -> 0.25. This is the precise,
    checkable statement of what the asymmetry buys: the regressor stops
    estimating the conditional median and starts estimating the conditional
    q-quantile.
    """
    return 1.0 / (1.0 + float(R))


# --------------------------------------------------------------- weights --
def preterm_weights_np(y_days, omega, s, tau=PRETERM_TAU_DAYS):
    """Per-row severity weight from the true target. numpy version.

    s <= 0 gives the hard class weight of Formulation A (omega on preterm rows,
    1 on term rows); s > 0 ramps it smoothly across tau, so 258 d and 260 d are
    not treated as different kinds of patient.
    """
    y = np.asarray(y_days, dtype=float)
    if omega == 1.0:
        return np.ones_like(y)
    if s <= 0:
        return np.where(y < tau, float(omega), 1.0)
    # exp on the negative branch only; overflow-safe for large (tau - y)/s
    u = (tau - y) / float(s)
    sig = np.where(u >= 0, 1.0 / (1.0 + np.exp(-np.clip(u, -60, 60))),
                   np.exp(np.clip(u, -60, 60)) / (1.0 + np.exp(np.clip(u, -60, 60))))
    return 1.0 + (float(omega) - 1.0) * sig


def preterm_weights(y_days, omega, s, tau=PRETERM_TAU_DAYS):
    """torch version, same definition. Accepts and returns a tensor."""
    if omega == 1.0:
        return torch.ones_like(y_days)
    if s <= 0:
        return torch.where(y_days < tau,
                           torch.full_like(y_days, float(omega)),
                           torch.ones_like(y_days))
    return 1.0 + (float(omega) - 1.0) * torch.sigmoid((tau - y_days) / float(s))


def n_eff(w):
    """Effective sample size after weighting: (sum w)^2 / sum w^2.

    Doc section 3: any omega large enough to matter is also large enough to cost
    you variance. Worth recording per fold rather than discovering later.
    """
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.square(w).sum())


# ------------------------------------------------------------------ loss --
def weighted_pinball(pred, target, weight, a=1.0, b=1.0):
    """Weighted asymmetric L1. a == b == 1 and weight == 1 gives nn.L1Loss.

    Normalising by sum(w) rather than n keeps the value on the scale of a mean
    absolute error, so it stays comparable to the unweighted runs and to the
    early-stopping / LR-plateau thresholds already tuned around it.
    """
    r = pred - target                                # + means predicted late
    per_row = weight * (a * r.clamp(min=0) + b * (-r).clamp(min=0))
    return per_row.sum() / weight.sum()


def weighted_pinball_np(pred, target, weight, a=1.0, b=1.0):
    """numpy twin of weighted_pinball, for scoring baselines without autograd."""
    r = np.asarray(pred, float) - np.asarray(target, float)
    w = np.asarray(weight, float)
    per_row = w * (a * np.clip(r, 0, None) + b * np.clip(-r, 0, None))
    return float(per_row.sum() / w.sum())


def make_objective(a, b):
    """Closure over (a, b) with the signature train() expects."""
    def objective(pred, target, weight):
        return weighted_pinball(pred, target, weight, a=a, b=b)
    objective.a, objective.b = float(a), float(b)
    return objective


# -------------------------------------------------------------- baseline --
def weighted_quantile(values, q, weights=None):
    """Weighted q-quantile: inf{ c : sum_i w_i 1[y_i <= c] / sum_i w_i >= q }.

    This is c*, the optimal CONSTANT under L_w (doc section 7), and it is the
    baseline the weighted model has to beat. The plain mean and median are no
    longer the right comparators once the objective is re-weighted: a model
    that beats the median but loses to c* has learned nothing except to predict
    lower, and a shifted baseline would have served just as well.

    The definition is the left-continuous inverse CDF - a real order statistic
    of the data, deliberately not interpolated, because that is exactly what
    minimises the weighted pinball loss.
    """
    v = np.asarray(values, dtype=float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / w.sum()
    i = int(np.searchsorted(cdf, q, side="left"))
    return float(v[min(i, len(v) - 1)])


def cstar(y_train_days, omega, R, s, tau=PRETERM_TAU_DAYS):
    """The optimal constant predictor under this cell's objective, in days."""
    w = preterm_weights_np(y_train_days, omega, s, tau)
    return weighted_quantile(y_train_days, q_from_ratio(R), w)


# ---------------------------------------------------------------- checks --
if __name__ == "__main__":
    # The reductions the doc promises, verified rather than asserted in prose.
    rng = np.random.default_rng(0)
    y = rng.uniform(190, 295, 400)
    p = y + rng.normal(0, 8, 400)

    a, b = ab_from_ratio(1.0)
    assert abs(a - 1) < 1e-12 and abs(b - 1) < 1e-12, "R=1 must give a=b=1"
    w1 = preterm_weights_np(y, 1.0, 7.0)
    assert np.allclose(w1, 1.0), "omega=1 must switch the severity weight off"
    mae = float(np.abs(p - y).mean())
    assert abs(weighted_pinball_np(p, y, w1, a, b) - mae) < 1e-10, \
        "omega=1, R=1 must reduce to plain MAE"

    # R = 2 -> the optimal constant is the 1/3 quantile
    for R in (1.0, 2.0, 3.0):
        a, b = ab_from_ratio(R)
        assert abs(a + b - 2) < 1e-12, "a + b = 2 gauge"
        q = q_from_ratio(R)
        c = weighted_quantile(y, q)
        # assert on the LOSS, not the location: at q = 0.5 with even n the
        # pinball loss is flat between the two middle order statistics, so the
        # argmin location is not unique but the minimum value is.
        grid = np.linspace(y.min(), y.max(), 4001)
        lmin = min(weighted_pinball_np(np.full_like(y, g), y, np.ones_like(y), a, b)
                   for g in grid)
        lc = weighted_pinball_np(np.full_like(y, c), y, np.ones_like(y), a, b)
        assert lc <= lmin + 1e-9, f"c* must minimise L_w (R={R})"
        print(f"  R={R}: a={a:.3f} b={b:.3f} q={q:.3f} c*={c:.1f} d  OK")

    # s -> 0 recovers the hard class weight
    wh = preterm_weights_np(y, 3.0, 0.0)
    wsoft = preterm_weights_np(y, 3.0, 1e-3)
    assert np.allclose(wh, wsoft, atol=1e-6), "s -> 0 must recover Formulation A"
    print(f"  n_eff check: omega=3, s=7 -> {n_eff(preterm_weights_np(y, 3.0, 7.0)):.1f}"
          f" of {len(y)} rows")
    print("preterm_loss: all checks pass")
