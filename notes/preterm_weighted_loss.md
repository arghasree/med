# Penalising preterm error more: a loss formulation

Target model: the gestational-age regressor in `train.py`, currently trained with
plain MAE (`nn.L1Loss`) on the min-max-scaled target.

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| $y_i$ | true gestational age of row $i$, in days |
| $\hat y_i$ | model prediction, same units |
| $\tau$ | preterm threshold in days (`PRETERM_THRESHOLD_DAYS`, 37 weeks = 259 d) |
| $z_i = \mathbb{1}[y_i < \tau]$ | preterm label, from the **true** target |
| $S = y_{\max} - y_{\min}$ | day-span of the target scaler (101 d in the current split) |
| $\tilde y = (y - y_{\min})/S$ | scaled target, what the network actually sees |
| $r_i = \hat y_i - y_i$ | signed residual, sign convention as in `fold_stats` |
| $p = \frac{1}{n}\sum_i z_i$ | preterm base rate in the training fold |

The optimiser works in scaled units; every weight below is a unitless multiplier,
so the formulation is identical in either unit and $\text{MAE}_{\text{days}} = S \cdot \text{MAE}_{\text{scaled}}$
continues to hold for the *unweighted* metric.

Current objective:

$$\mathcal{L}_{\text{MAE}} = \frac{1}{n}\sum_{i=1}^{n} |r_i|$$

---

## 2. Three different things "penalise preterm more" can mean

These are not interchangeable. Decide which one you want before writing code.

1. **Subgroup weighting** — errors on preterm *patients* matter more, in either
   direction. Fixes the fact that preterm rows are a minority and the model can
   score well by serving the majority.
2. **Directional asymmetry** — for any patient, predicting *too high* a
   gestational age is worse than predicting too low, because it under-states
   risk. A missed preterm case costs more than a false alarm.
3. **Severity weighting** — the earlier the birth, the more an error costs; 28
   weeks is not 36 weeks. A continuous version of (1).

(1) and (3) are weights on **who**; (2) is a weight on **which way you were
wrong**. The recommended objective in §6 combines them.

A constraint that governs all three: **the weight must be a function of $y_i$
only, never of $\hat y_i$.** Then each $w_i$ is a per-sample constant, and the
loss stays piecewise-linear and convex in the prediction — the same optimisation
problem MAE poses, only re-weighted. Weighting by *predicted* preterm status
instead makes the penalty jump as the prediction crosses $\tau$ during training:
non-convex, discontinuous, and it rewards the model for parking predictions just
above the threshold.

---

## 3. Formulation A — class-weighted L1

$$w_i = \begin{cases} \omega & \text{if } z_i = 1 \ (\text{preterm}) \\ 1 & \text{otherwise}\end{cases}
\qquad
\mathcal{L}_A = \frac{\sum_i w_i\,|r_i|}{\sum_i w_i}$$

Dividing by $\sum_i w_i$ rather than $n$ keeps the loss on the scale of a mean
absolute error, so its value stays comparable to the unweighted runs, and to the
`ReduceLROnPlateau` / early-stopping thresholds already tuned around it.

**Choosing $\omega$.** Two defensible anchors:

- *Balanced*: each group contributes half the total loss.
  $$\omega_{\text{bal}} = \frac{1-p}{p}$$
  At $p \approx 0.3$ this gives $\omega \approx 2.3$.
- *Explicit clinical ratio*: set $\omega$ to how many term-day-errors you would
  trade for one preterm-day-error. This is a judgement call, and stating it as a
  number in the paper is more honest than hiding it in a class balance.

**What it changes.** For a constant predictor, the minimiser of $\mathcal{L}_A$
is the **weighted median** of the training targets, not the plain median — see
§7, this matters for the baseline comparison.

**Cost.** Weighting shrinks the effective sample size:

$$n_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$

With 87 training rows, $p = 0.3$ and $\omega = 3$, $n_{\text{eff}} \approx 70$.
Any $\omega$ large enough to matter is also large enough to cost you variance.

---

## 4. Formulation B — smooth severity weight

Formulation A treats 258 days and 260 days as different kinds of patient. If you
believe cost rises continuously as gestation shortens, ramp it:

$$w_i = 1 + (\omega - 1)\,\sigma\!\left(\frac{\tau - y_i}{s}\right),
\qquad \sigma(u) = \frac{1}{1 + e^{-u}}$$

with $s$ the softness in days ($s \approx 7$, one week, is a reasonable default;
$s \to 0$ recovers Formulation A). Or, if cost should keep growing for the
earliest births rather than saturating at $\omega$:

$$w_i = 1 + \kappa \cdot \frac{\max(0,\ \tau - y_i)}{S}$$

which is linear in prematurity and reaches $1 + \kappa \cdot (\tau - y_{\min})/S$
at the earliest birth in the data.

Both are still functions of $y_i$ alone, so §2's convexity constraint holds.

---

## 5. Formulation C — directional asymmetry (pinball)

Split the residual into over- and under-prediction:

$$r_i^{+} = \max(r_i, 0) \quad (\text{predicted too late — under-states risk}),
\qquad r_i^{-} = \max(-r_i, 0) \quad (\text{false alarm})$$

$$\ell_i = a\,r_i^{+} + b\,r_i^{-}, \qquad a > b > 0$$

This is the pinball (quantile) loss up to a constant factor:

$$a\,r^{+} + b\,r^{-} = (a+b)\,\rho_q(y - \hat y), \qquad q = \frac{b}{a+b}$$

so **penalising over-prediction by $a/b$ turns the regressor from a conditional
median estimator into a conditional $q$-quantile estimator with $q = b/(a+b) < 1/2$.**
That is the precise, checkable statement of what asymmetry buys: the whole
prediction distribution shifts down to the $q$-th quantile. With $a/b = 2$,
$q = 1/3$.

Consequences worth stating explicitly:

- Predictions become **deliberately biased low**. `bias_days` in `fold_stats`
  will go negative by construction; that is the intent, not a bug.
- Overall MAE will get *worse*. MAE is minimised by the median, and you have
  just asked for something else. Judge the model on subgroup metrics and on
  threshold sensitivity, not on pooled MAE (§8).

---

## 6. Recommended objective — combine (severity × direction)

$$\boxed{\ \mathcal{L}_w = \frac{1}{\sum_i w_i}\sum_{i=1}^{n} w_i\left(a\,r_i^{+} + b\,r_i^{-}\right)\ }$$

with

$$w_i = 1 + (\omega - 1)\,\sigma\!\left(\frac{\tau - y_i}{s}\right), \qquad a + b = 2,\ \ a \ge b$$

Fixing $a + b = 2$ keeps the asymmetry a pure rotation: at $a = b = 1$ the term
reduces to $|r_i|$ exactly, so $\mathcal{L}_w$ collapses to the current MAE when
$\omega = 1, a = b = 1$. Three interpretable knobs:

| Knob | Meaning | Neutral value | Suggested range |
|---|---|---|---|
| $\omega$ | how much more a preterm patient's error counts | 1 | 1 – 4 |
| $a/b$ | how much worse over-prediction is than under-prediction | 1 | 1 – 3 |
| $s$ | width in days of the preterm/term transition | — | 3 – 14 |

Gradient with respect to the prediction (what the network sees):

$$\frac{\partial \mathcal{L}_w}{\partial \hat y_i} = \frac{w_i}{\sum_j w_j}\cdot
\begin{cases} a & r_i > 0 \\ -b & r_i < 0 \end{cases}$$

Constant magnitude per sample, exactly like L1 — the weighting changes *how
loud* each row is, never the shape of the gradient. Robustness to outliers is
preserved, which is the reason MAE was chosen here in the first place.

---

## 7. What must change downstream

Four things break quietly if you weight the loss and change nothing else.

**Selection.** `train()` currently monitors unweighted val MAE and restores the
best epoch on it. If you train on $\mathcal{L}_w$ but select on MAE, you select
against your own objective. Monitor $\mathcal{L}_w$ on the validation fold —
same weights, computed from val-fold targets.

**The baseline.** `compare_models.py` scores "always the train mean" and "always
the train median". Under $\mathcal{L}_w$ neither is the right constant. The
optimal constant becomes the **weighted $q$-quantile** of the training targets:

$$c^{\star} = \inf\left\{c : \frac{\sum_i w_i \,\mathbb{1}[y_i \le c]}{\sum_i w_i} \ge q\right\},
\qquad q = \frac{b}{a+b}$$

A weighted model that beats the plain median but loses to $c^{\star}$ has learned
nothing except to predict lower — add $c^{\star}$ as a third baseline row before
claiming anything.

**Reporting.** Pooled MAE stops being the headline. Report, per fold:
$\text{MAE}_{\text{preterm}}$, $\text{MAE}_{\text{term}}$, the weighted loss, and
the threshold-classification numbers `fold_stats` already computes
(`preterm_sensitivity`, `preterm_specificity`). The pair
$(\text{MAE}_{\text{preterm}}, \text{MAE}_{\text{term}})$ is the real result.

**Comparability.** Weighted losses from different $(\omega, a, b)$ are not
comparable to each other. Compare runs on the unweighted subgroup metrics; use
the weighted loss only for optimisation and epoch selection within one setting.

---

## 8. Implementation sketch

Fits the existing structure — the weights are per-row constants computed once
from the targets, so they ride along with the fold tensors.

```python
def preterm_weights(y_days, tau, omega, softness):
    """Per-row loss weight from the TRUE target only (see section 2)."""
    if softness <= 0:                                   # hard threshold
        return torch.where(y_days < tau, omega, 1.0)
    return 1.0 + (omega - 1.0) * torch.sigmoid((tau - y_days) / softness)


def weighted_pinball(pred, target, weight, a=1.0, b=1.0):
    """Weighted asymmetric L1. a == b == 1 and weight == 1 gives nn.L1Loss."""
    r = pred - target                                   # + means predicted late
    per_row = weight * (a * r.clamp(min=0) + b * (-r).clamp(min=0))
    return per_row.sum() / weight.sum()
```

Wiring:

1. Build `w_train`, `w_val`, `w_test` alongside `tensors[...]` in `main()`, from
   `d["y_train_days"]` etc. — days, not scaled units, so $\tau$ and $s$ stay
   readable.
2. Replace `loss_fn = nn.L1Loss()` with a closure over $(a, b)$ and index the
   weights by the batch: `weighted_pinball(model(X[idx]), y[idx], w[idx], a, b)`.
3. Keep a **second, unweighted** `nn.L1Loss` for `evaluate()` so `history` and
   `metrics.json` keep reporting plain MAE in days.
4. Monitor the weighted val loss for best-epoch selection; record both in
   `history` so the training-curve figure can show them together.
5. Record $(\omega, a, b, s, \tau)$ in `cfg` — they belong in the checkpoint, and
   `compare_models.py` needs them to reconstruct $c^{\star}$.

---

## 9. Choosing the constants

Do not tune $\omega$ and $a/b$ on the test fold. Sweep them like any other
hyperparameter, select on the validation fold, and report the trade-off:

- Grid: $\omega \in \{1, 1.5, 2, 3\}$, $a/b \in \{1, 1.5, 2\}$, $s = 7$ fixed.
- For each cell, run the existing seed sweep and keep the best-val run.
- Plot $\text{MAE}_{\text{preterm}}$ against $\text{MAE}_{\text{term}}$ on the
  validation fold — one point per cell. The useful settings are the Pareto
  frontier; everything behind it is strictly worse.
- Score only the chosen cell on test, once.

**The degenerate check.** Increasing $\omega$ or $a/b$ always improves preterm
MAE for a while, because shifting *every* prediction down improves it. Before
claiming the weighting taught the model anything about preterm patients,
confirm the model beats $c^{\star}$ (§7) at the same $(\omega, a, b)$. If it does
not, the weighting bought a constant shift, and a shifted baseline would have
served just as well.

---

## 10. Caveats specific to this dataset

- **87 training rows.** At $p \approx 0.3$ that is roughly 26 preterm rows.
  $\omega = 3$ takes $n_{\text{eff}}$ to about 70 (§3) while concentrating the
  gradient on 26 rows, several of which are in every batch. Expect the seed
  spread to widen; the existing `sweep.py` will show it.
- **A weighted loss cannot create signal.** The current models sit at or below
  the median baseline (test $R^2 \approx 0$). Re-weighting redistributes error
  between subgroups; it does not add information. If the unweighted model is at
  baseline, the weighted one will be too — just with its errors moved.
- **The threshold is already in the metrics.** `fold_stats` derives preterm
  classification by thresholding the regression output at $\tau$. If preterm
  *classification* is the actual goal, a direct classifier — or the two-headed
  setup in `ensembles.py` — is a better instrument than a regressor bent toward
  one tail.
