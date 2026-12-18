# What `base_head_router.py $COMMON --base-loss mae` does

```bash
COMMON="--folds-from results/auc/config.json --heads 4 --disagree 0 --temperature 5 --device cuda"
python base_head_router.py $COMMON --base-loss mae --out results/base_head_router_mae
```

In one sentence: per fold it fits the plain-MAE `mlp_8x2`, freezes it, bolts
4 winner-take-all heads onto its trunk next to the original readout (head 0),
trains pairwise routers to pick one of the 5 heads per row, and scores every
resulting system on the held-out fold.

`$COMMON` is defined only inside `run_base_head_router.sh` (line 35). Typed in
a shell where it is unset, it expands to nothing: the other four flags equal
the script's defaults, but `--folds-from` is lost and the script silently
builds a fresh `StratifiedKFold(seed=0)` instead of the shared folds. The
first line of output says which one you got (`5 folds from partitions.main`
vs `fresh StratifiedKFold`).

## 1. Setup (`main`)

| Step | What happens |
|---|---|
| Data | `load_raw` stacks the two CSVs: 135 rows (43 preterm, 92 term), 23 features, target = gestational age in days. Preterm = GA < tau = 259 d. |
| Folds | `load_folds` finds no `fold_val_idx` in `results/auc/config.json`, so it reads `partitions["main"]`: 5 test folds of 27 rows each. |
| Device | `cuda`; if torch sees no GPU it warns and falls back to CPU. |
| Output dir | `results/base_head_router_mae/` is created if missing. Existing CSVs there are overwritten at the end. |

## 2. Per fold (`run_fold`)

Row counts in every fold: 91 train / 17 inner-val / 27 test (the 108
non-test rows are split 85/15, stratified on preterm, seed 0).

### 2a. Base model -- this is what `--base-loss mae` selects

`fit_model(..., objective=None)`: `GestationalAgeMLP` 23 -> 8 -> 8 -> 1
(ReLU, dropout 0.3), trained with `nn.L1Loss` on the min-max-scaled target,
Adam lr 1e-3, batch 16, 100 epochs, `ReduceLROnPlateau` (patience 40), best
inner-val epoch restored. No row weights: `om` and `s` are passed but unused
when `objective` is `None`. Scalers are fit on the 91 training rows only.

This is the same base as `disagree_heads.py` and `binary_router.py`, which is
why this run (and not the `weighted` one) is comparable with
`results/disagree_lambda0` and `results/binary_router`.

The model is then split: trunk `z(x)` (8-d penultimate activation) and
readout `(w0, b0)`, both frozen from here on.

### 2b. Which rows the heads train on

`--head-rows hard` (default): training rows the base puts on the wrong side
of 259 d. In the logged run that was 35 / 34 / 36 / 21 / 39 rows per fold,
almost all term babies predicted preterm (142 term vs 23 preterm in total).

### 2c. The 4 trainable heads (`train_heads_anchor`)

- Head 0: `p_0 = z . w0 + b0`, the base output, no parameters.
- Heads 1-4: `p_k = z . (w0 + dw_k) + b0 + db_k`, with `dw`, `db` zero at
  start, so all 5 heads are identical at epoch 0.
- Loss per row: `sum_k W_k * |p_k - y|`, where `W` puts 0.95 on the nearest
  head and leaks 0.05 / 5 = 0.01 to each head. `--disagree 0` removes the
  disagreement bonus, so this is plain WTA.
- Full-batch Adam, lr 1e-2, 500 epochs. The kept epoch is the one with the
  lowest mean min-over-heads error **on the same training rows** (not
  inner-val); it landed at epochs 479-498.
- Cold start: ties go to index 0, so head 0 owns every row at step 1 and the
  4 heads move together on the leak alone; they then peel off one at a time.

After training, heads 1-4 are re-indexed by mean training prediction
(head 1 = lowest GA). Head 0 stays head 0.

### 2d. Reference systems

`head0_base`, `global_median` (training median for everyone), `heads_avg`
(all 5), `trained_heads_avg` (heads 1-4), `best_fixed_head` (lowest training
MAE), `oracle` (nearest head to the truth, needs `y`), and two multinomial
logistic routers fit to predict the training winner: `routed_logit_scores`
(the 5 predictions) and `routed_logit_scores_x` (predictions + 23 features).

### 2e. Pairwise routers (`binary_router.train_router`)

Four variants, each an MLP (2 x 32, ReLU) that outputs
`p_ij = P(head i beats head j | x)` from `[z, yhat_i, yhat_j]`, plus 4-d
head embeddings in B and D.

| Variant | Target | Head embeddings |
|---|---|---|
| A | hard: `1[L_i < L_j]` | no |
| B | hard | yes |
| C | soft: `sigmoid((L_j - L_i) / 5 d)` | no |
| D | soft | yes |

`L_k = |yhat_k - y|` in days. Training: BCE over all 10 unordered pairs of
each row, each pair flipped with probability 0.5, Adam lr 1e-3, weight decay
1e-4, batch 16, 300 epochs, seed 31. The checkpoint is the epoch with the
best sequential-tournament MAE on the 17 inner-val rows.

Two decision rules are then applied to every variant:

- **sequential**: start at head 0; for j = 1..4 switch to j if `p_wj < 0.5`.
  "Keep the original model unless a head beats it."
- **roundrobin**: mean symmetrised win probability against the other 4,
  argmax.

A reverse-order tournament is also computed and stored in `rows.csv`, but
only as an order-sensitivity diagnostic; it is not scored as a system.

### 2f. Scoring

Every system gets `subgroup_scores` on the 27 test rows: MAE all / preterm /
term, bias, and sensitivity / specificity / accuracy from thresholding the
prediction at 259 d.

## 3. What gets written

Printed: a header, one line per fold, the pooled table, per-head traffic, and
router diagnostics. Files in `results/base_head_router_mae/`:

| File | Content |
|---|---|
| `systems.csv`, `systems_summary.csv` | per-fold scores; mean and sd over folds |
| `systems_pooled.csv` | scores on all 135 test rows pooled |
| `rows.csv` | per row: truth, 5 head predictions, oracle head, every router's pick |
| `head_traffic.csv` | rows each head receives at each stage, by class |
| `head_dynamics.csv`, `head_stats.csv` | WTA training curves; per-head stats, `dw` norm, `db` |
| `router_dynamics.csv`, `router_diagnostics.csv` | per-epoch router table; pair accuracy, regret, how often head 0 is kept |
| `test_pairs.csv` | `p_ij`, `p_ji` and both losses for every ordered pair of every test row |
| `fold_summary.csv`, `config.json` | per-fold counts; all arguments and the fold indices |

No figures: those come from `plots_base_head_router.py --dir ...`, which the
sbatch script runs afterwards.

## 4. What it produced (job 1590125, 104 s on one GPU)

Pooled over the 135 test rows, MAE in days:

| System | All | Preterm | Term | Sens | Spec |
|---|---|---|---|---|---|
| oracle (ceiling) | 7.79 | 17.39 | 3.30 | 0.72 | 0.99 |
| best_fixed_head (head 1) | 15.84 | 28.55 | 9.90 | 0.33 | 0.89 |
| global_median | 16.16 | 36.67 | 6.57 | 0.00 | 1.00 |
| routed_logit_scores_x | 16.17 | 26.63 | 11.29 | 0.44 | 0.83 |
| router_B_roundrobin (best pairwise) | 16.31 | 31.49 | 9.21 | 0.21 | 0.93 |
| router_D_sequential | 17.44 | 24.89 | 13.96 | 0.47 | 0.71 |
| head0_base | 18.51 | 18.89 | 18.33 | 0.74 | 0.45 |

Three things to read off it:

1. **No router beats a constant choice.** Always using head 1 (15.84) is
   better than every pairwise router (16.31-17.90), and so is predicting the
   training median for everyone (16.16). The oracle at
   7.79 shows the heads contain the answer; the routers cannot find it
   (pair accuracy 0.63-0.65, top-1 agreement with the oracle below the
   0.415 majority rate for all four variants).
2. **The trained heads are all "predict later" heads.** In WTA training,
   head 0 kept all 23 misclassified preterm rows and only 2 term rows; heads
   1-4 won 140 term rows and zero preterm rows. Their average has bias
   +15.9 d and sensitivity 0.16.
3. **Lower MAE is bought with preterm rows.** The base has the best preterm
   MAE (18.89) and sensitivity (0.74) of any non-oracle system. Every system
   that improves overall MAE does it by fixing term rows and giving up
   preterm ones.

Head 0 reproduces the base exactly (`head0_vs_model_max_abs_days` = 0.0 in
every fold), and all 5 heads win at least one row in train and test.

## 5. Before running it again

- Run it through `sbatch run_base_head_router.sh` or inside `salloc`, not on
  the login node.
- It overwrites the CSVs in `results/base_head_router_mae/`. The figures in
  `figures/` stay as they are until the plot script is rerun.
