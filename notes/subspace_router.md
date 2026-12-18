# What `subspace_router.py` does

```bash
sbatch run_subspace_router.sh
# which runs
COMMON="--folds-from results/auc/config.json --base-loss balanced --heads 2 --n-models 3 --device cuda"
python subspace_router.py $COMMON --out results/subspace_router
python plots_subspace_router.py --dir results/subspace_router --theme light
```

In one sentence: per fold it fits the class-balanced `mlp_8x2`, freezes its
trunk, trains 3 heads (the base's own last layer + 2 new ones) by
winner-take-all on the rows the base misclassifies, then routes every test
row to the head picked by the **mode of 3 classifiers, each trained on a
small random subset of the input features**. The subset size is tuned
without touching the test fold.

**Status: written, not run.** Nothing in this note comes from output; there
are no results yet. Not even a syntax check has been run.

## Files

| File | Role |
|---|---|
| `subspace_router.py` | the experiment |
| `plots_subspace_router.py` | 13 figures from the CSVs, refits nothing |
| `run_subspace_router.sh` | sbatch: 1 x L40S (`--gres=gpu:l40s:1`), 4 CPUs, 8 GB, 1 h; main run + plots, ablations commented |

Reused, unchanged: `pca_latent.fit_model` (base fit), `preterm_loss.make_objective`,
`cv_weighted.subgroup_scores` (scoring), and from `disagree_heads.py`:
`Heads`, `load_folds`, `wta_weights`, `wrong_mask`, `split_model`,
`target_affine`, `to_days`, `mae`.

## 1. Setup (`main`)

| Step | What happens |
|---|---|
| Data | `load_raw`: 135 rows (NPTB rows 0-91, then PTB), 23 features, target = GA in days, preterm = GA < tau = 259 d. |
| Folds | `--folds-from results/auc/config.json` -> `partitions["main"]`, the same 5 test folds as every other run. Without the flag it silently builds a fresh `StratifiedKFold(seed=0)`; the first printed line says which. |
| Device | `--device cuda` (now the default); falls back to CPU with a warning if torch sees no GPU. |
| Inner split | the 108 non-test rows -> 85 % train / 15 % inner-val, stratified on preterm, seed 0 (91 / 17 rows). |

## 2. Per fold (`run_fold`)

### 2a. Base model (request item 1)

`--base-loss balanced`, the same call `base_head_router.py` makes:
`fit_model(objective=make_objective(1, 1), om = n_term / n_preterm, s = 0)`.
Preterm training rows weigh n_term / n_preterm and term rows weigh 1, so each
class carries half the loss. Architecture `GestationalAgeMLP` 23 -> 8 -> 8 -> 1,
Adam 1e-3, batch 16, 100 epochs, best inner-val epoch kept.

Then `split_model`: trunk `z(x)` (8-d) is frozen, and the readout `(w0, b0)`
becomes the starting point of head 0. The base's own test predictions are kept
as the system `base_original`, since head 0 will change.

`weighted` and `mae` are still available as `--base-loss` choices.

### 2b. Which rows the heads see

`--head-rows hard` (default): training rows the base puts on the wrong side
of 259 d (`wrong_mask`). The correctly classified training rows are kept as
**anchor rows**. Head 0 is always measured on them, and trained on them only
if `--head0-anchor > 0`. With `--head-rows all`, every training row is in the
WTA set and there are no anchor rows.

### 2c. The 3 heads, all trained by WTA (`train_heads`) (request items 2-3)

```
head k:  p_k(x) = z(x) . (w0 + dw_k) + b0 + db_k        k = 0, 1, 2
```

- **Head 0 = the base's last layer, trainable** (`--head0 trainable`). It
  starts exactly at the base (`dw_0 = db_0 = 0`) and competes in the WTA like
  the others. This is the change from `base_head_router.py`, where head 0 was
  frozen.
- **Heads 1, 2** start at the base readout + N(0, 0.05) noise on `dw`, `db`
  (`--init-noise`). This is needed because if all three start identical and
  all train, argmin ties hand every row to head 0. Heads 1-2 then get only
  the eps leak, which is a constant multiple of head 0's gradient, and Adam
  (scale invariant) gives all three the same update forever. They would never
  separate.
- Loss per row: `sum_k W_k |p_k - y|`, where `W` = 0.95 on the nearest head
  plus 0.05 / 3 leaked to every head (`wta_weights`, `--wta-eps 0.05`). Plain
  WTA, no disagreement bonus.
- Optional: `+ lambda * mean |p_0 - y|` over the anchor rows
  (`--head0-anchor lambda`, default 0 = off), to keep head 0 good on the rows
  the base already gets right.
- Full batch, Adam lr 1e-2, 500 epochs. The kept epoch is the lowest mean
  min-over-heads error on the WTA rows (+ the anchor term when on).
- `--head0 frozen` reproduces base_head_router's head 0 (a gradient hook
  zeroes head 0's update), as an ablation.
- After training, heads 1-2 are re-indexed by mean training prediction
  (head 1 = lower GA). Head 0 stays head 0.

### 2d. Fixed reference systems

`base_original`, `head0_trained`, `head1_fixed`, `head2_fixed` (each head
serving every row), `best_fixed_head` (lowest training MAE), `heads_avg`,
`global_median`, `oracle` (nearest head to the truth: a ceiling that needs
`y`).

### 2e. The subspace router (`subspace_router`) (request items 4-6)

**Labels.** Every router row gets its oracle head = `argmin_k |p_k - y|`.
Router rows are train + inner-val (`--router-rows trainval`, the default) or
train only.

**Members.** `--n-models 3` classifiers. Member j sees only its own random
subset of `m` of the 23 **original input features** (scaled with the fold's
training scaler, not the trunk `z`), drawn without replacement and
independently per member (`--disjoint` makes them non-overlapping when
3m <= 23). Each is a `StandardScaler + LogisticRegression(C = 1)` by default;
`--router-model tree | knn | mlp` swaps the model. A fit set with only one
live head gives a constant member.

**Vote (request item 5).** Each member's argmax head; the row goes to the
**mode**. Every row is tagged with its pattern:

| pattern | meaning |
|---|---|
| unanimous | all 3 agree |
| majority | 2 vs 1 |
| tie | all 3 differ (possible with 3 voters and 3 heads) |

A tie is settled by `--tie-break`: `proba` (default, the highest summed
predicted probability), `head0` (keep the base readout) or `random`.

**Tuning m (the hyperparameter).**
- Grid `--subset-sizes 1 2 3 4 6 8 12 16 23` (m = 23 means every member sees
  every feature, so the vote collapses to one model: a built-in check).
- For each m, `--draws 10` independent draws of the 3 subsets (seeded by
  `[seed, fold, m, draw]`, so a draw is the same whatever the grid).
- Each (m, draw) is scored by **5-fold CV over the router rows**
  (`--tune-on cv`; the same CV splits for every m and draw). Alternatively
  `--tune-on val` fits on train and scores on the 17 inner-val rows (this
  forces `--router-rows train`).
- Score = routed MAE (`--tune-metric mae`; also `balanced` = mean of preterm
  and term MAE, or `acc` = agreement with the oracle head).
- **m\*** = the m with the best score averaged over draws (smaller m on a
  tie). The deployed draw at m\* is the best-scoring one
  (`--select-draw best`) or draw 0 (`first`). The final members are refit on
  all router rows.
- The **test fold is never used to choose**. Every (m, draw) is also scored
  on test and saved to `sweep.csv`, only so the plots can show how the choice
  holds up.

**Router systems scored:**

| system | what it is |
|---|---|
| `router_vote` | the tuned 3-member mode: **the system** |
| `router_soft_vote` | the same 3 members, argmax of averaged probabilities |
| `router_member1..3` | each member alone |
| `router_full_features` | one classifier of the same kind on all 23 features |

Router diagnostics per fold: m\*, draw\*, top-1 agreement with the oracle for
the vote / soft vote / full-feature model / each member, the majority-class
rate (always naming the most common label), the rate of each vote pattern
and its accuracy, regret vs the oracle, and how often head 0 is kept.

### 2f. Scoring

Every system gets `subgroup_scores` on the 27 test rows: MAE all / preterm /
term, bias, RMSE, and sensitivity / specificity / accuracy from thresholding
at 259 d. They are also pooled over all 135 test rows (one confusion matrix
per system).

A fold whose WTA set has fewer rows than heads skips heads and router, and
only the base and median are scored. Pooling uses only folds with every
system.

## 3. What gets written (`results/subspace_router/`)

| File | Content |
|---|---|
| `systems.csv`, `systems_summary.csv`, `systems_pooled.csv` | per-fold scores; mean and sd over folds; pooled test rows |
| `rows.csv` | per split and row: truth, original base, the 3 heads, oracle head, each member's pick, vote, vote pattern, soft vote, full-feature pick, WTA membership |
| `sweep.csv` | per fold, m, draw: tuning MAE / balanced MAE / accuracy, test MAE (all / preterm / term), test accuracy, pattern rates; `selected` marks (m\*, draw\*) |
| `subsets.csv` | per fold, m, draw, member: feature indices and names |
| `head_dynamics.csv` | per fold, epoch, head: rows won (preterm / term), mean prediction, MAE on won rows, head 0's MAE on the anchor rows |
| `head_stats.csv` | per fold, split, head: MAE by class, level, shift from the original base, \|dw\|, db |
| `head_traffic.csv` | rows each head receives at each stage (WTA set, oracle, router labels, vote, ...) |
| `router_diagnostics.csv` | the per-fold router table above |
| `fold_summary.csv`, `config.json` | counts, m\*, the chosen feature subsets, head 0's shift; all arguments, feature names, fold indices |

Printed: per-fold line (base, retrained head 0, oracle, vote, m\*), the
pooled table, the m sweep, head traffic, and router accuracies.

## 4. Figures (`plots_subspace_router.py`)

Each is written as PNG + PDF + a CSV of the plotted numbers to
`<dir>/figures/` (`--theme both` adds `figures_dark/`).

| Figure | Question it answers |
|---|---|
| `sr_subset_sweep` | **How small should m be?** Routed MAE and accuracy vs m (tuning curve dashed, test curve solid), base / head 0 / best fixed / oracle lines, which m\* each fold chose |
| `sr_draw_spread` | How much does the luck of the feature draw matter at each m? |
| `sr_vote_patterns` | How often do the members agree, and is a unanimous vote more often right? |
| `sr_members` | Does the vote beat each member, the all-feature model and the majority class? |
| `sr_feature_usage` | Which features do the deployed members use; does including a feature lower tuning MAE? |
| `sr_mae_ladder` | Every system's test MAE: all / preterm / term |
| `sr_classify` | Sensitivity and specificity at tau per system |
| `sr_head_dynamics` | Which head wins which rows during WTA, and does head 0 forget the rows the base got right? |
| `sr_head_traffic` | Rows each head receives: WTA set, oracle, router labels, vote |
| `sr_head_mae` | Each head's level and error by class, next to the original base |
| `sr_head0_shift` | What retraining the base's last layer did, row by row |
| `sr_selection` | Oracle head vs routed head (vote, all features), preterm / term |
| `sr_pred_vs_true` | Original base, retrained head 0 and the vote against true GA |

## 5. Ablations in `run_subspace_router.sh` (commented out)

| Flag | Isolates |
|---|---|
| `--head0-anchor 1` | head 0 also held to the correctly classified rows |
| `--head0 frozen` | what training the base's last layer buys (= base_head_router's head 0) |
| `--router-model tree --tree-depth 3` | non-linear members instead of logistic regression |

## 6. Open points before running

- **Duplicate GPU request in the sbatch.** Line 7 `#SBATCH --gpus=1` (added
  outside my edits) duplicates line 5 `--gres=gpu:l40s:1`. Keep one; the
  cluster guidance prefers the typed `--gres`.
- A whole L40S is far more than this needs. A fractional request would do,
  but the two cluster docs disagree on its syntax (`gpu:l40s:4:1` vs
  `gpu:l40s.4:1`), so it was not used.
- Only the torch part (base, heads) uses the GPU. The router is sklearn, on
  the CPUs.
- Every design choice above that the request did not pin down is a flag:
  head 0 drifting on the correctly classified rows (literal setting, anchor
  off), original features rather than `z` for the router, logistic members,
  CV tuning on MAE, best draw at m\*, probability tie-break.
