# Contrastive representations for the GA router and heads

Does a learned contrastive embedding help the preterm/term router, the two
per-regime regression heads, both, or neither -- compared with the *same*
downstream models on standardised raw features?

Nothing in here submits itself. Two Slurm scripts live in the repo root.

---

## Run it

```bash
# 1. smoke tests first. Read them. STOP.
sbatch run_contrastive_smoke.sh          # ~minutes, 4 CPUs
#   -> results/contrastive/smoke/smoke_results.json  + the job log

# 2. only then, the full experiment
sbatch run_contrastive_full.sh           # 16 CPUs, ~133k tiny encoder fits
#   -> results/contrastive/{per_fold,fold_means,summary,collapse_diagnostics}.csv
#      results/contrastive/config.json
```

Either can be run directly once the environment is loaded:

```bash
module load StdEnv/2023 python/3.11.5 scipy-stack/2024a
source /scratch/arghasre/venv/bin/activate
cd /scratch/arghasre/olson
python -m contrastive.run_smoke --out results/contrastive/smoke
python -m contrastive.run_full  --out results/contrastive --augment both --n-jobs 8

# figures (run_contrastive_full.sh already does this at the end)
python -m contrastive.plots --dir results/contrastive
```

Useful flags on `run_full`: `--augment {on,off,both}`, `--designs D0 D2`,
`--partitions main rep0`, `--seeds 0 1`, `--max-folds 2` (debug),
`--corrupt-mode {bernoulli,fixed_k}`, `--folds-from <config.json>`.

**Environment note.** Every other `run_*.sh` in this repo activates
`/home/arghasre/scratch/BGD_venv`, but that venv is Python 3.10 and its
site-packages contains neither `torch` nor `scikit-learn`.
`/scratch/arghasre/venv` is Python 3.11.5 with torch 2.12.1 and scikit-learn
1.8.0 -- which is what `results/auc/config.json` recorded for the last run --
so both scripts point there. That venv has no `scipy`, which `sklearn` imports,
so both scripts also load `scipy-stack/2024a` -- the release whose numpy is
1.26.4, the same version the venv already carries, so scipy 1.13.1 is
ABI-matched. Change the `source` line if that is not the environment you meant.

---

## Files

| file | what it holds |
|---|---|
| `data.py` | the 135-row table in canonical row order, the GA unit check, the label-vs-source audit, partition loading |
| `losses.py` | SupCon and Rank-N-Contrast, vectorised, plus slow loop references for the unit test |
| `encoders.py` | the 23->32->16 encoder, the 16->8 projection, SCARF corruption, training, collapse diagnostics |
| `pipeline.py` | one outer fold: inner selection, refit, predict, score |
| `run_smoke.py` | the six smoke tests |
| `run_full.py` | all folds, the paired analysis, the outputs |
| `plots.py` | the seven figures; reads the CSVs, refits nothing |
| `latent_pca.py` | PCA of every embedding, preterm vs term; refits the selected encoders (`sbatch run_contrastive_latent_pca.sh`) |

---

## What is held fixed

**Row order.** `data.py` reuses `data_preprocess.load_raw`, so rows are NPTB
first (0-91) then PTB (92-134). The fold indices saved in
`results/*/config.json` are positions in that order; re-concatenating the CSVs
by hand would silently shuffle every existing result.

**Folds.** `results/auc/config.json` already carries 11 partitions x 5 outer
folds (`main`, `rep0`..`rep9`), with `main` identical to
`results/weighted/config.json`'s. Those are reused exactly. If they are ever
missing, `data.py` builds 11 stratified 5-fold partitions with seeds 0-10 and
saves them to `results/contrastive/partitions.json`.

**Target.** The target column is renamed to `ga`. `detect_ga_units` decides days
vs weeks from the data (median > 100 -> days) and picks the threshold 259 or 37
accordingly. Rows whose `ga`-derived label disagrees with their `source_file`
are listed at the top of every run. `source_file` is a diagnostic column and is
rejected if it ever reaches `feature_matrix`.

**Nesting.** Outer folds come from disk. Everything fitted -- scaler, encoder(s),
router, heads, blend threshold -- sees outer-training rows only. Hyperparameters
are chosen in an inner stratified 3-fold split of the outer-training rows, and
each inner split refits its own scaler and encoder, so an inner validation row
is as unseen as an outer test row. `assert_disjoint` runs on every outer and
inner split.

---

## Encoder

    encoder     23 -> 32 -> 16, ReLU            the 16-d embedding
    projection  16 -> 8, then L2-normalise      only the loss sees this

Adam, lr 1e-3, weight decay 1e-4, full batch. Epochs tuned from {100, 300},
temperature from {0.1, 0.2, 0.5}. Five seeds per outer fold; seeds are averaged
within a fold before anything is compared.

The spec writes "23 -> 32 -> 16 (ReLU)", so ReLU is applied at both layers and
the embedding is non-negative -- the same as SCARF. A dead unit therefore shows
up as an exactly-zero embedding dimension, which the collapse diagnostic counts.
`EMBED_ACTIVATION` in `encoders.py` is the one line to change to check the
alternative.

---

## Augmentation is a factor, not a hyperparameter

`--augment {on,off,both}` (default `both`). Every contrastive design is run both
ways and both are reported, as `D2_aug` and `D2_noaug`. The inner loop never
selects it.

* **on**: two SCARF-style views per row. A random fraction `c` of a row's
  features is replaced by a value resampled from that feature's column in the
  current training set, redrawn every epoch. `c` tuned in {0.1, 0.2, 0.3}.
  `--corrupt-mode bernoulli` (default, SCARF's rule: Bernoulli(c) per feature)
  or `fixed_k` (exactly round(c*23) features per row).
* **off**: one view per row, the original standardised features. No corruption,
  no `c` grid. SupCon positives are the other rows with the same preterm label;
  RnC compares the anchor against all other rows.

Both losses use one code path for 1 or 2 views. The view count only changes how
many rows are in the stack; self-pairs are excluded by masking the diagonal of
the M x M similarity matrix and nothing else. With one view that is "every other
row"; with two views the other view of the same row stays in, which is what both
losses want.

---

## Designs

| | router reads | preterm head reads | term head reads |
|---|---|---|---|
| **D0** | standardised raw features | same | same |
| **D1** | SupCon encoder on all training rows | same | same |
| **D2** | RnC encoder on all training rows | same | same |
| **D3** | SupCon encoder on all training rows | RnC encoder fitted on preterm training rows only | RnC encoder fitted on term training rows only |

For D3 both head encoders are applied to every test row, since the regime is
unknown at test time. D3's no-router single ridge reads the router encoder --
the only D3 encoder fitted on all training rows.

## Downstream models (identical across designs)

* Router: L2 logistic regression, `C` in {0.01, 0.1, 1, 10},
  `class_weight="balanced"`.
* Heads: ridge per regime, `alpha` in {0.1, 1, 10, 100}; preterm head on preterm
  training rows, term head on term training rows.
* Predictions scored: `soft` (`p*f_preterm + (1-p)*f_term`), `hard` (threshold on
  `p`), `single_ridge` (one ridge on the embedding, no router), and the
  `groupmean_soft` / `groupmean_hard` reference heads.
* Reference baseline: `constant` = training median GA, one row per fold.

**Selection rule**, the same for every design, so designs differ only in the
representation:

1. For each encoder config `E = (epochs, tau, c)`: fit it on each inner-training
   split, then on the inner-validation splits pick `C` by mean AUC, `alpha_pre`
   by mean MAE on true-preterm rows, `alpha_term` by mean MAE on true-term rows,
   and the single-ridge `alpha` by mean overall MAE -- each component judged on
   its own job.
2. `score(E)` = mean inner soft-blend MAE at those picks; `E*` minimises it.
3. The hard-route threshold is chosen on the inner **out-of-fold** router
   probabilities at `(E*, C*)` to maximise balanced accuracy. Ties go to the
   lower threshold (the more sensitive rule). The test fold is never involved.

---

## Outputs

| file | one row per |
|---|---|
| `per_fold.csv` | partition x fold x seed x design x prediction type |
| `fold_means.csv` | partition x fold x design x prediction type (seeds averaged -- the 55 units of analysis) |
| `summary.csv` | design x prediction type: means, SDs, and the paired differences vs D0 |
| `collapse_diagnostics.csv` | partition x fold x seed x design x encoder component |
| `config.json` | every grid, seed, fold source, version, and the criterion |
| `figures/` | seven figures, each as PNG + PDF + a companion CSV of the drawn values |

`summary.csv` carries, for each design against D0 on the same folds:
`d_<metric>_mean`, `d_<metric>_sd`, `d_<metric>_frac_won`, and the p25 / median /
p75 of the paired differences -- the spread, not only the mean.

**Pre-registered success criterion** (in `config.json`, fixed before the run):

> A design succeeds if, against D0 on the same folds: preterm MAE improves, term
> MAE worsens by no more than 2 days, and the mean paired preterm gain is larger
> than one SD of the paired differences.

Evaluated on the soft blend (the headline) and reported for every prediction
type. `summary.csv` breaks it into `crit_preterm_improves`,
`crit_term_within_2d`, `crit_gain_exceeds_sd` and `meets_criterion`, so a design
that fails says which clause it failed. Every design is reported, including the
ones that lose.

---

## Figures

`run_contrastive_full.sh` draws them at the end of the run. To redraw without
refitting anything:

```bash
python -m contrastive.plots --dir results/contrastive --theme light   # or dark
```

Each figure is written as PNG + PDF plus a companion CSV of the values it drew,
following the repo's `viz_style` convention.

| | answers |
|---|---|
| `c1_design_compare` | every design's MAE overall / preterm / term, with all 55 fold values behind the mean |
| `c2_paired_vs_d0` | the core result: per-fold paired differences against D0, one panel per design x metric. A mean sitting inside its own scatter is a null result, and this is where you see that |
| `c3_criterion` | the pre-registered criterion drawn as an accept region -- term worsening on x, preterm gain in units of its own SD on y. A design lands in the box or it does not |
| `c4_router_quality` | AUC, balanced accuracy, sensitivity, specificity per design |
| `c5_router_value` | soft vs hard vs the no-router single ridge, against the constant and group-mean baselines. Does the router earn its place on that representation? |
| `c6_heads_vs_groupmean` | the head-only check: each ridge head against its regime's training mean, on true-regime rows |
| `c7_collapse` | PCA components for 95% variance and near-zero dimensions, per design and encoder component |

**Embedding PCA** (`latent_pca.py`, writes `results/contrastive/latent_pca/`).
run_full saves no weights, so each encoder is refitted at the settings its fold
x seed selected, and the refit is checked against the stored router AUC and
collapse std. `lp_pca_<partition>_f<fold>_s<seed>` draws PC1-PC2 per design
(PCA on training rows, held-out rows projected); `lp_separation` pools silhouette
and held-out kNN label purity, computed in the full embedding, over all 55 folds.

Designs are **faceted, not coloured**: there are seven of them and `viz_style`'s
palette is validated for four series, so colour is only ever used inside a panel
for at most three categories. Every panel shows the per-fold points, not just a
mean -- the spread is the result here, and a table of seven means would hide it.

---


## The smoke tests

`run_smoke.py` runs six checks on one outer fold (main, fold 0), one seed.
They are alarms, not results.

1. **Loss decreases** -- SupCon and RnC, augment on and off. Reports first, last,
   min and the first-10 / last-10 means.
2. **Collapse check** -- per-dimension std of the 16-d embedding, how many dims
   are near zero (absolute and relative), and how many PCA components carry 95%
   of the variance. Flags when 1-2 components dominate. Reported, never a
   failure -- it is a diagnostic.
3. **Planted signal** -- adds a synthetic feature = standardised `ga` + N(0, 0.1)
   and requires RnC + ridge to get clearly better: MAE ratio <= 0.80 **and** a
   drop of >= 2 days. If this fails the pipeline is broken and nothing else in
   the run means anything.
4. **Shuffled labels** -- permutes `ga` among the training rows (test rows keep
   their true values). Router AUC must land within 0.15 of 0.5 and the soft MAE
   within 25% of the constant baseline.
5. **Leakage asserts** -- every outer fold disjoint; the scaler saw exactly the
   training rows; and a spy wrapped around `train_encoder` during a real D3 fold
   checks that no encoder was ever handed more rows than the training split has.
6. **Loss unit tests** -- SupCon and RnC against literal loop transcriptions of
   the formulas on three tiny hand-made batches (1 view, 2 views, and one with a
   tie in `ga` so the `>=` in RnC's `S_ij` is exercised), at two temperatures.

Exit status is 0 only if 1 and 3-6 pass.
