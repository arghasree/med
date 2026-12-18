# Cascading disagreement heads

This file covers three things. `cascade_heads.py` fits the cascade.
`plots_cascade_heads.py` draws its figures. `run_cascade_heads.sh` runs the
experiment and its ablation. None of them has been run yet.

The experiment is the cascade version of `disagree_heads.py`. The heads are
trained one after another in a chain, not side by side with winner-take-all.
Each head is trained on the rows the one before it still gets wrong. Each head
also has a disagreement term that pushes it away from the models before it.

---

## 1. What the cascade is

For each fold:

1. **Base model.** Fit the same plain-MAE `mlp_8x2` that `disagree_heads.py`
   uses. The fit uses the same inner validation split and the same seed. Split
   it into a **frozen trunk** `z(x)` and a frozen output layer `(w0, b0)`.

2. **Heads.** Every head reads out the same frozen latent:

   ```
   pred_k(x) = z(x) · (w0 + dw_k) + (b0 + db_k)
   ```

   `dw_k` and `db_k` start at zero, and they are the only parameters that
   train. The trunk is never updated.

3. **Stages.** The rows each head trains on (all training rows, never test
   rows):

   | stage | trains on |
   |---|---|
   | head 0 | `H_0`: every training row the **base** puts on the wrong side of τ = 259 d |
   | head k | `H_k`: the rows of `H_{k-1}` that **head k−1** still misclassifies |

   This is the default, `--pool nested`. `--pool all` gives head k every
   training row head k−1 misclassifies, not just rows from `H_{k-1}`.

4. **Stopping.** The chain ends at the first of these:
   - `--heads` stages have been trained (default 4)
   - fewer than `--min-stage-rows` rows are left (default 3)
   - a stage fixes **none** of its rows. The next head would get exactly the
     same rows. At λ = 0 it would learn the same head again.

   So the number of heads can differ between folds. `fold_summary.csv` records
   `n_heads` for each fold.

## 2. The loss

Each stage fits all of its own rows. There is no winner-take-all, because each
stage has only one head. The disagreement term then pushes the head away from
**the base model and every earlier head**, which are all frozen by the time
head k trains:

```
L_k =  mean_{i ∈ H_k} |pred_k(x_i) − y_i|
     − λ · mean_{i ∈ H_k} mean_{j < k} min(|pred_k(x_i) − prev_j(x_i)|, cap)
```

- `prev_0` is the base model, and `prev_1 … prev_{k−1}` are the earlier heads.
- The **cap** (`--disagree-cap`, 30 d) matters for the same reason as in
  `disagree_heads.py`. The bonus is subtracted from the loss, so without a cap
  the loss is unbounded below and the head runs off to ±∞.
- **λ = 0.5** is the main run. **λ = 0** is the ablation: a plain cascade on
  the same code path. The disagreement is still logged at λ = 0, but it is not
  optimised.
- **Checkpoint:** each head keeps the epoch with the lowest **fit** term on its
  own rows. This is in-sample, as in `disagree_heads.py`. No validation rows
  are used.
- **Head 0 starts identical to the base.** At that point the gradient of |·|
  is 0, so the disagreement term does nothing until the fit term has moved the
  head. It isn't a bug, but it means head 0 is mostly shaped by fitting its
  rows.

## 3. Cross-validation

- The same 5 folds as the WTA runs (`--folds-from results/auc/config.json`).
- Everything is fit on the training part of each fold: the base model, the
  stage rows, every head, and every router. The test fold is used only for
  scoring.

## 4. Routing and scoring (test fold)

These match `disagree_heads.py` so the numbers can be compared directly.

| system | what it is | usable at test time? |
|---|---|---|
| `base` | the base mlp_8x2 | yes |
| `global_median` | median training GA for everyone | yes (baseline) |
| `heads_avg` | mean over the heads | yes |
| `heads_routed` | head picked by the **centroid** router | yes |
| `heads_routed_logit_scores` | picked by logistic regression on the head predictions | yes |
| `heads_routed_logit_scores_x` | the same, plus the input features | yes |
| `routed_constants*` | same routing, but each head replaced by a constant (median GA of its training winners) | yes (control) |
| `heads_oracle` | the head closest to the true GA | **no**, upper bound |
| `cascade_oracle` | go down the chain and take the first head that puts the row on the correct side of τ, or the last head if none does | **no**, upper bound |

The routers are fit on the **training** rows. Each training row is labelled
with the head that predicted it best.

`cascade_stages.csv` also runs the chain **on the test fold, using the true
labels**. It shows which held-out rows would reach stage k and whether head k
fixes them. This is a diagnostic of the cascade, not a system.

## 5. SHAP

With `--shap`, each fold explains the base and every head on the test rows. It
uses the same code as `disagree_heads.py --shap`:

- **Method:** interventional permutation SHAP (48 orderings, split into
  forward/reverse pairs to reduce noise).
- **Background:** 64 of the fold's training rows.
- **Units:** days, on the raw questionnaire answers.
- **Same draws for every head:** all heads and the base use the same orderings
  and the same background rows. So when two heads' SHAP values differ, the
  heads really differ; it isn't sampling noise.
- **Checks:** the SHAP values plus the base value add up exactly to each
  prediction. `fold_summary.csv` records the size of any error in that sum and
  any mismatch with the heads' saved predictions.

The output format matches the WTA run, so `plots_disagree_shap.py` reads it
without changes.

## 6. Output files

`results/cascade_heads/` (λ = 0.5) and `results/cascade_heads_lambda0/` (λ = 0):

| file | contents |
|---|---|
| `cascade_stages.csv` | per fold, per stage, train and test: rows handed in, rows fixed, previous-stage MAE and head MAE on those rows, best epoch |
| `training_dynamics.csv` | per fold, stage and epoch: fit MAE, disagreement, loss, rows still wrong |
| `systems.csv`, `systems_summary.csv` | test MAE and accuracy per system (per fold, then averaged) |
| `test_predictions.csv` | per test row: true GA, base, every head (NaN where the chain stopped early), routed head for each router, oracle head, `cascade_oracle` |
| `router_diagnostics.csv` | each router's accuracy against the oracle head |
| `fold_summary.csv` | hard rows, number of heads, SHAP checks |
| `preds/cascade_f<k>.npz` | test predictions per fold |
| `shap/cascade_f<k>.npz`, `shap_values.csv` | SHAP values per fold and in one long table |
| `config.json` | every argument and the fold indices |

## 7. Figures

`plots_cascade_heads.py` writes to `<dir>/figures/` (light) and
`<dir>/figures_dark/` (dark).

| figure | question it answers |
|---|---|
| `ch_stage_funnel` | How many rows does each stage get, and how many does it fix? Train and test. |
| `ch_stage_mae` | On the rows it was given, does head k beat the stage before it? If train improves and test doesn't, the head memorised its few rows. |
| `ch_dynamics` | Fit MAE and disagreement over the epochs, per stage, one line per fold. |
| `ch_mae_ladder` | Test MAE for every system, with the other λ run beside it (`--ablation`). |
| `dh_all_heads` | Every head's prediction for every test subject, sorted by true GA. The preterm region is shaded; true GA is shown as ▲ for preterm and ○ for term. |
| `dhs_head_similarity` | For each subject, the cosine between two heads' SHAP vectors, raw and with the base's SHAP subtracted. **Preterm is orange, term is blue**, and each group has its own median. |

The SHAP figures are limited to `dhs_head_similarity` and `dh_all_heads`, as
requested.

**Pooling across folds.** In the WTA setting, head k in one fold has nothing
to do with head k in another fold. Here head k is **stage k in every fold**,
so `dh_all_heads` can combine all folds. The similarity plot still shows each
fold separately.

**Colours.** In `dh_all_heads`, preterm and term are shown with shading and
marker shape rather than colour, because the colours already identify the
heads.

## 8. Running it

These scripts don't submit anything:

```bash
sbatch run_cascade_heads.sh
```

The job script runs both λ values with `--shap`, then plots each run with the
other as its ablation. To redraw one figure later, run it inside a job or
`salloc`, not on the login node:

```bash
python plots_cascade_heads.py --dir results/cascade_heads \
    --ablation results/cascade_heads_lambda0 --only similarity --theme both
```

Other options:
- `--router logit_scores_x` picks which router's choice is highlighted.
- `--pool all` and `--delta weight` (a bias-frozen variant) are available on
  `cascade_heads.py`.

## 9. How it differs from the other scripts

| | `disagree_heads.py` | `cascade_heads.py` | `cascade_last_layer.py` (older) |
|---|---|---|---|
| base loss | plain MAE | plain MAE | weighted loss (ω, R) |
| how heads are trained | all together, winner-take-all | one after another, each on the previous head's mistakes | one after another, each on the previous head's mistakes |
| disagreement term | between the heads, per row | with the base and every earlier head | none |
| trunk | frozen or trainable | frozen | frozen |
| router | centroid and two logistic | centroid and two logistic | trust region |
| stops training when | fixed number of epochs | fixed number of epochs, best fit kept | every row is fixed |
