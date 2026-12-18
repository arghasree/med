# Disagreeing last-layer heads on the base model's hard rows

Write-up of the `disagree_heads.py` pipeline, its four runs, and the preterm/term
error split. All numbers are pooled over the 5 outer folds of the `main`
partition in `results/auc/config.json` (135 test rows: 43 preterm, 92 term;
preterm = GA < 259 d).

## 1. Question
# Disagreeing last-layer heads on the base model's hard rows

Write-up of the `disagree_heads.py` pipeline, its four runs, and the preterm/term
error split. All numbers are pooled over the 5 outer folds of the `main`
partition in `results/auc/config.json` (135 test rows: 43 preterm, 92 term;
preterm = GA < 259 d).

## 1. Question

The base `mlp_8x2` (plain MAE) puts about 46% of test rows on the wrong side of
tau = 259 d. The hypothesis was that those hard rows have several plausible
GA values that a single regressor averages together. If so, K heads trained to
**disagree** could each cover one mode, and a router could pick the right one.

## 2. Construction

Per outer fold:

1. **Base fit.** Train `mlp_8x2` (width 8, depth 2, dropout 0.3, Adam 1e-3,
   15% inner validation, early stopping) on outer-train rows.
2. **Hard rows.** Threshold the base predictions at 259 d. The training rows on
   the wrong side (21 to 39 per fold) are the "hard" set.
3. **K = 4 heads** grafted onto the base readout:

   `pred_k(x) = z(x) · (w0 + Δw_k) + (b0 + Δb_k)`

   w0 and b0 are frozen, and Δw_k and Δb_k start at 0. The heads are trained
   for 500 epochs (head lr 1e-2) on the hard rows with:
   - **Winner-take-all fit**: `mean_i min_k |pred_k − y|`, with ε = 0.05
     smoothing so a head that stops winning isn't dead.
   - **Capped disagreement bonus**: `−λ · mean_{k<j} min(|p_k − p_j|, 30 d)`,
     with λ = 0.5. The cap keeps the heads from running to ±∞.
4. **Routing.** An oracle (the head closest to the truth) sets the ceiling.
   Deployable routers are fit on the training-row winners:
   - `centroid`: nearest training-winner centroid in latent space.
   - `logit_scores`: multinomial LR on the 4 head predictions.
   - `logit_scores_x`: the same LR plus the scaled inputs.

   Each router also routes a **constant-per-head control**
   (`routed_constants*`), so every router has a matched no-model baseline.

### Settings (`run_disagree.sh`)

| Setting | Dir | What changes |
|---|---|---|
| trunk frozen | `results/disagree_frozen` | Only Δw and Δb train (main variant). |
| trunk trainable | `results/disagree_trunk` | The trunk z(·) trains too. w0 and b0 stay frozen. |
| λ = 0 | `results/disagree_lambda0` | No disagreement term: plain multiple-choice learning. |
| weight-only | `results/disagree_weightonly` | Δb frozen, so heads can differ only through weights. |

### Null-hypothesis checks the script writes

The core worry: 4 heads that each sit near a constant would reproduce the
oracle numbers while being only a **1-D quantisation of the GA axis**. The
script writes these checks for that:

- `head_stats`: head prediction spread, to spot collapse.
- `kmedians_baseline`: head means vs k-medians centers of the training GA.
- `per_head_winners`: each head vs the median GA of the rows it wins.
  `nonbias_sd_vs_base` measures how much a head is more than a bias shift.
- `input_dependence`: predictions after shuffling inputs between subjects.
- `specialisation`: whether a single GA threshold predicts which head wins.
- `ga_overlap`: overlap between the GA ranges of rows each head wins.

## 3. Results

### 3.1 Overall MAE (days, mean ± SD over folds)

| System | frozen | trunk | λ = 0 | weight-only |
|---|---|---|---|---|
| base mlp_8x2 | 18.5 ± 2.1 | 18.5 | 18.5 | 18.5 |
| global median (constant) | 16.2 ± 1.4 | 16.2 | 16.2 | 16.2 |
| heads avg | 20.6 ± 2.7 | 16.3 ± 2.4 | **15.6 ± 1.4** | 22.2 ± 3.0 |
| heads routed (centroid) | 34.5 ± 6.6 | 24.1 ± 6.0 | 20.3 ± 2.8 | 35.7 ± 6.9 |
| routed constants (centroid) | 35.8 | 24.3 | 20.9 | 38.2 |
| heads routed (logit_scores)¹ | 17.2 ± 0.4 | – | – | – |
| routed constants (logit_scores)¹ | 16.3 ± 1.1 | – | – | – |
| heads routed (logit_scores_x)¹ | 18.5 ± 2.6 | – | – | – |
| heads oracle (uses y) | 7.0 ± 1.2 | 8.4 ± 2.4 | 6.6 ± 1.1 | 6.8 ± 1.2 |
| k-medians oracle (4 constants, uses y) | **5.7 ± 1.1** | 5.7 | 5.7 | 5.7 |

¹ The logit routers were added after the other three settings ran, so only
`disagree_frozen` has them.

No deployable system beats the global median by a meaningful margin. The best
one, λ = 0 heads avg (15.6), is the setting **without** the disagreement term.

### 3.2 Preterm vs term error distribution

Figure: `results/disagree_mae_split/mae_split.png` (table in `mae_split.csv`).
Script: `plot_disagree_mae_split.py`.

| MAE (days), preterm / term | frozen | trunk | λ = 0 | weight-only |
|---|---|---|---|---|
| base | 18.9 / 18.3 | 18.9 / 18.3 | 18.9 / 18.3 | 18.9 / 18.3 |
| heads avg | **15.4** / 23.0 | 23.0 / 13.2 | 27.4 / **10.1** | 15.8 / 25.2 |
| routed (centroid) | 30.7 / 36.2 | 34.8 / 19.1 | 33.8 / 14.0 | 30.9 / 37.9 |
| oracle | 9.3 / 5.9 | 10.3 / 7.5 | 10.5 / 4.7 | 7.4 / 6.5 |

- **Heads avg trades one regime for the other.** With disagreement (frozen,
  weight-only), the head ensemble spans roughly 200 to 300 d, so its average
  drops toward the preterm range: preterm error falls (18.9 → 15.4) and term
  error rises (18.3 → 23.0). Without disagreement (λ = 0) the heads cluster
  in the term range, which gives the reverse pattern (27.4 / 10.1). Neither
  setting improves both regimes over the base.
- **Centroid routing is worse than no routing everywhere.** In frozen and
  weight-only its term-row errors are bimodal (IQR about 7 to 70 d). Term
  rows get sent to the ~200 d head, which costs about 70 d each.
- **Preterm stays the hard regime.** Preterm oracle error is higher than term
  in every setting, and preterm rows are the base model's largest errors (up to
  68 d).

### 3.3 What the diagnostics say

| Diagnostic (mean over folds, test) | frozen | trunk | λ = 0 | weight-only |
|---|---|---|---|---|
| Winner predictable from a GA threshold alone | 0.92 | 0.87 | 0.85 | 0.87 |
| Winner changes when inputs are shuffled | 0.27 | 0.43 | 0.46 | 0.37 |
| Gap from head means to k-medians centers (d) | 23.0 | 18.2 | 5.4 | 20.6 |
| Head means (d) | 300 / 199 / 274 / 234 | 310 / 226 / 269 / 248 | 291 / 231 / 270 / 278 | 291 / 200 / 272 / 233 |
| Head prediction SD (d) | 15.5 / 3.7 / 7.0 / 6.8 | 15.0 / 8.2 / 10.9 / 8.5 | 13.8 / 8.8 / 10.1 / 11.0 | 16.3 / 2.0 / 12.1 / 7.7 |

Read against the null hypothesis:

1. **The heads partition the target axis, not the input space.** A single GA
   threshold predicts the winning head 85 to 92% of the time. In frozen, which
   has the most disagreement pressure, shuffling inputs between subjects
   changes the winner for only 27% of rows.
2. **Without disagreement, the heads are k-medians.** At λ = 0 the head means
   sit 5 d from the target's own k-medians centers. The disagreement term
   pushes them apart (about 20 d gap), but mostly by adding bias: head 1 in
   frozen and weight-only sits near 200 d with SD 2 to 4 d, a near-constant
   below almost every row's GA. Its mean offset from the base is about −54 d.
3. **The oracle ceiling comes from quantisation.** Four constants chosen with
   the truth (k-medians oracle, 5.7 d) beat every learned head oracle (6.6 to
   8.4 d). In frozen, the learned heads' advantage over the base is therefore
   not evidence that they model anything input-dependent.
4. **Weight-only doesn't rescue it.** With bias frozen, the heads still reach
   the same ~200/233/272/291 layout via weights (head 1 SD 2 d, offset
   −54 d). Weight-only deltas are enough to shift a head's level, so this
   ablation doesn't separate "real" heads from bias shifts as intended.
5. **Routing is the binding constraint.** In frozen, centroid routing beats
   the majority head only 36% of the time on test (majority-head rate 0.70).
   The logit routers reach 0.59 to 0.61, still below majority, and
   `logit_scores` routing heads (17.2) loses to routing constants the same way
   (16.3).

### 3.4 Logistic router on the head scores (frozen only)

Figure: `results/disagree_mae_split/router_logit_scores_breakup.png`, with the
table in `router_logit_scores_breakup.csv`. Script:
`plot_logit_router_breakup.py`.

For each row the error splits exactly as
`|routed − y| = |oracle − y| + (|routed − y| − |oracle − y|)`. The first
term is error the heads make even with a perfect router. The second is the
routing penalty, which is non-zero only on misrouted rows. The figure shows
this split per regime, next to the matrix of routed head vs winning head.
*Numbers pending the figure run.*

## 4. Conclusion

The disagreement hypothesis is **not supported**. The heads learn a coarse
quantisation of GA that a threshold on the (unknown) target explains. The
oracle numbers are matched by four truth-picked constants. No router
recovers the winning head from inputs well enough to beat a constant
prediction. The disagreement term makes things worse: λ = 0 is the best
setting on every deployable system. Per regime, any preterm gain from a
setting is paid for on term rows.

## 5. Caveats and loose ends

- **Only one partition.** These are the 5 `main` folds, not all 11 × 5, so
  fold SDs are from n = 5.
- **Shuffle test gap.** `sd_shuffled_days == sd_real_days` exactly in
  `input_dependence.csv`. Shuffling rows between subjects permutes the
  predictions, so their SD can't change, which makes that column
  uninformative. `mean_abs_change_days` and `winner_change_rate_on_shuffle`
  are the usable signals.
- **Missing figures.** `run_disagree.sh` (job 1095712) skipped four
  `plots_disagree.py` figures in every setting (`all_heads`, `disagreement`,
  `pred_dist`, `scatter`) because of a `pred_heads_avg_days` column-parsing
  bug. `head_cols()` is fixed now, but none of the four settings have been
  re-plotted.
- **Stale settings.** Trunk, λ = 0 and weight-only predate the logit routers.
  Re-running them would complete the router rows of table 3.1.
- **Averaging.** Per-head winner stats (3.3) are averaged over folds where the
  head won at least one test row, so they are not weighted by row count.

## Files

| What | Where |
|---|---|
| Pipeline | `disagree_heads.py` |
| Per-setting figures | `plots_disagree.py` → `results/disagree_*/figures{,_dark}` |
| Preterm/term split | `plot_disagree_mae_split.py`, `run_disagree_mae_split.sh` → `results/disagree_mae_split/` |
| Job | `run_disagree.sh` (log `logs/disagree_1095712.out`) |

The base `mlp_8x2` (plain MAE) puts about 46% of test rows on the wrong side of
tau = 259 d. The hypothesis was that those hard rows have several plausible
GA values that a single regressor averages together. If so, K heads trained to
**disagree** could each cover one mode, and a router could pick the right one.

## 2. Construction

Per outer fold:

1. **Base fit.** Train `mlp_8x2` (width 8, depth 2, dropout 0.3, Adam 1e-3,
   15% inner validation, early stopping) on outer-train rows.
2. **Hard rows.** Threshold the base predictions at 259 d. The training rows on
   the wrong side (21 to 39 per fold) are the "hard" set.
3. **K = 4 heads** grafted onto the base readout:

   `pred_k(x) = z(x) · (w0 + Δw_k) + (b0 + Δb_k)`

   w0 and b0 are frozen, and Δw_k and Δb_k start at 0. The heads are trained
   for 500 epochs (head lr 1e-2) on the hard rows with:
   - **Winner-take-all fit**: `mean_i min_k |pred_k − y|`, with ε = 0.05
     smoothing so a head that stops winning isn't dead.
   - **Capped disagreement bonus**: `−λ · mean_{k<j} min(|p_k − p_j|, 30 d)`,
     with λ = 0.5. The cap keeps the heads from running to ±∞.
4. **Routing.** An oracle (the head closest to the truth) sets the ceiling.
   Deployable routers are fit on the training-row winners:
   - `centroid`: nearest training-winner centroid in latent space.
   - `logit_scores`: multinomial LR on the 4 head predictions.
   - `logit_scores_x`: the same LR plus the scaled inputs.

   Each router also routes a **constant-per-head control**
   (`routed_constants*`), so every router has a matched no-model baseline.

### Settings (`run_disagree.sh`)

| Setting | Dir | What changes |
|---|---|---|
| trunk frozen | `results/disagree_frozen` | Only Δw and Δb train (main variant). |
| trunk trainable | `results/disagree_trunk` | The trunk z(·) trains too. w0 and b0 stay frozen. |
| λ = 0 | `results/disagree_lambda0` | No disagreement term: plain multiple-choice learning. |
| weight-only | `results/disagree_weightonly` | Δb frozen, so heads can differ only through weights. |

### Null-hypothesis checks the script writes

The core worry: 4 heads that each sit near a constant would reproduce the
oracle numbers while being only a **1-D quantisation of the GA axis**. The
script writes these checks for that:

- `head_stats`: head prediction spread, to spot collapse.
- `kmedians_baseline`: head means vs k-medians centers of the training GA.
- `per_head_winners`: each head vs the median GA of the rows it wins.
  `nonbias_sd_vs_base` measures how much a head is more than a bias shift.
- `input_dependence`: predictions after shuffling inputs between subjects.
- `specialisation`: whether a single GA threshold predicts which head wins.
- `ga_overlap`: overlap between the GA ranges of rows each head wins.

## 3. Results

### 3.1 Overall MAE (days, mean ± SD over folds)

| System | frozen | trunk | λ = 0 | weight-only |
|---|---|---|---|---|
| base mlp_8x2 | 18.5 ± 2.1 | 18.5 | 18.5 | 18.5 |
| global median (constant) | 16.2 ± 1.4 | 16.2 | 16.2 | 16.2 |
| heads avg | 20.6 ± 2.7 | 16.3 ± 2.4 | **15.6 ± 1.4** | 22.2 ± 3.0 |
| heads routed (centroid) | 34.5 ± 6.6 | 24.1 ± 6.0 | 20.3 ± 2.8 | 35.7 ± 6.9 |
| routed constants (centroid) | 35.8 | 24.3 | 20.9 | 38.2 |
| heads routed (logit_scores)¹ | 17.2 ± 0.4 | – | – | – |
| routed constants (logit_scores)¹ | 16.3 ± 1.1 | – | – | – |
| heads routed (logit_scores_x)¹ | 18.5 ± 2.6 | – | – | – |
| heads oracle (uses y) | 7.0 ± 1.2 | 8.4 ± 2.4 | 6.6 ± 1.1 | 6.8 ± 1.2 |
| k-medians oracle (4 constants, uses y) | **5.7 ± 1.1** | 5.7 | 5.7 | 5.7 |

¹ The logit routers were added after the other three settings ran, so only
`disagree_frozen` has them.

No deployable system beats the global median by a meaningful margin. The best
one, λ = 0 heads avg (15.6), is the setting **without** the disagreement term.

### 3.2 Preterm vs term error distribution

Figure: `results/disagree_mae_split/mae_split.png` (table in `mae_split.csv`).
Script: `plot_disagree_mae_split.py`.

| MAE (days), preterm / term | frozen | trunk | λ = 0 | weight-only |
|---|---|---|---|---|
| base | 18.9 / 18.3 | 18.9 / 18.3 | 18.9 / 18.3 | 18.9 / 18.3 |
| heads avg | **15.4** / 23.0 | 23.0 / 13.2 | 27.4 / **10.1** | 15.8 / 25.2 |
| routed (centroid) | 30.7 / 36.2 | 34.8 / 19.1 | 33.8 / 14.0 | 30.9 / 37.9 |
| oracle | 9.3 / 5.9 | 10.3 / 7.5 | 10.5 / 4.7 | 7.4 / 6.5 |

- **Heads avg trades one regime for the other.** With disagreement (frozen,
  weight-only), the head ensemble spans roughly 200 to 300 d, so its average
  drops toward the preterm range: preterm error falls (18.9 → 15.4) and term
  error rises (18.3 → 23.0). Without disagreement (λ = 0) the heads cluster
  in the term range, which gives the reverse pattern (27.4 / 10.1). Neither
  setting improves both regimes over the base.
- **Centroid routing is worse than no routing everywhere.** In frozen and
  weight-only its term-row errors are bimodal (IQR about 7 to 70 d). Term
  rows get sent to the ~200 d head, which costs about 70 d each.
- **Preterm stays the hard regime.** Preterm oracle error is higher than term
  in every setting, and preterm rows are the base model's largest errors (up to
  68 d).

### 3.3 What the diagnostics say

| Diagnostic (mean over folds, test) | frozen | trunk | λ = 0 | weight-only |
|---|---|---|---|---|
| Winner predictable from a GA threshold alone | 0.92 | 0.87 | 0.85 | 0.87 |
| Winner changes when inputs are shuffled | 0.27 | 0.43 | 0.46 | 0.37 |
| Gap from head means to k-medians centers (d) | 23.0 | 18.2 | 5.4 | 20.6 |
| Head means (d) | 300 / 199 / 274 / 234 | 310 / 226 / 269 / 248 | 291 / 231 / 270 / 278 | 291 / 200 / 272 / 233 |
| Head prediction SD (d) | 15.5 / 3.7 / 7.0 / 6.8 | 15.0 / 8.2 / 10.9 / 8.5 | 13.8 / 8.8 / 10.1 / 11.0 | 16.3 / 2.0 / 12.1 / 7.7 |

Read against the null hypothesis:

1. **The heads partition the target axis, not the input space.** A single GA
   threshold predicts the winning head 85 to 92% of the time. In frozen, which
   has the most disagreement pressure, shuffling inputs between subjects
   changes the winner for only 27% of rows.
2. **Without disagreement, the heads are k-medians.** At λ = 0 the head means
   sit 5 d from the target's own k-medians centers. The disagreement term
   pushes them apart (about 20 d gap), but mostly by adding bias: head 1 in
   frozen and weight-only sits near 200 d with SD 2 to 4 d, a near-constant
   below almost every row's GA. Its mean offset from the base is about −54 d.
3. **The oracle ceiling comes from quantisation.** Four constants chosen with
   the truth (k-medians oracle, 5.7 d) beat every learned head oracle (6.6 to
   8.4 d). In frozen, the learned heads' advantage over the base is therefore
   not evidence that they model anything input-dependent.
4. **Weight-only doesn't rescue it.** With bias frozen, the heads still reach
   the same ~200/233/272/291 layout via weights (head 1 SD 2 d, offset
   −54 d). Weight-only deltas are enough to shift a head's level, so this
   ablation doesn't separate "real" heads from bias shifts as intended.
5. **Routing is the binding constraint.** In frozen, centroid routing beats
   the majority head only 36% of the time on test (majority-head rate 0.70).
   The logit routers reach 0.59 to 0.61, still below majority, and
   `logit_scores` routing heads (17.2) loses to routing constants the same way
   (16.3).

## 4. Conclusion

The disagreement hypothesis is **not supported**. The heads learn a coarse
quantisation of GA that a threshold on the (unknown) target explains. The
oracle numbers are matched by four truth-picked constants. No router
recovers the winning head from inputs well enough to beat a constant
prediction. The disagreement term makes things worse: λ = 0 is the best
setting on every deployable system. Per regime, any preterm gain from a
setting is paid for on term rows.

## 5. Caveats and loose ends

- **Only one partition.** These are the 5 `main` folds, not all 11 × 5, so
  fold SDs are from n = 5.
- **Shuffle test gap.** `sd_shuffled_days == sd_real_days` exactly in
  `input_dependence.csv`. Shuffling rows between subjects permutes the
  predictions, so their SD can't change, which makes that column
  uninformative. `mean_abs_change_days` and `winner_change_rate_on_shuffle`
  are the usable signals.
- **Missing figures.** `run_disagree.sh` (job 1095712) skipped four
  `plots_disagree.py` figures in every setting (`all_heads`, `disagreement`,
  `pred_dist`, `scatter`) because of a `pred_heads_avg_days` column-parsing
  bug. `head_cols()` is fixed now, but none of the four settings have been
  re-plotted.
- **Stale settings.** Trunk, λ = 0 and weight-only predate the logit routers.
  Re-running them would complete the router rows of table 3.1.
- **Averaging.** Per-head winner stats (3.3) are averaged over folds where the
  head won at least one test row, so they are not weighted by row count.

## Files

| What | Where |
|---|---|
| Pipeline | `disagree_heads.py` |
| Per-setting figures | `plots_disagree.py` → `results/disagree_*/figures{,_dark}` |
| Preterm/term split | `plot_disagree_mae_split.py`, `run_disagree_mae_split.sh` → `results/disagree_mae_split/` |
| Job | `run_disagree.sh` (log `logs/disagree_1095712.out`) |
