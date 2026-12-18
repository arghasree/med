# FinnBrain: how the data is prepared for the XGBoost model

Everything lives in `finnbrain/`:
Code `finnbrain_xgb.py`  ·  Job `run_finnbrain_xgb.sh`  ·  Results `results/`  ·  Logs `logs/`.
The raw data is read from `../data/FinnBrain_data/` and is not copied.

**Goal:** predict how long a pregnancy lasts (gestational age in weeks) and judge how
well that prediction picks out preterm births (before 37 weeks).

---

## 1. Loading the four files

The data comes as four Excel files that all describe the same 3,691 women:

| File | What it holds |
|---|---|
| `OTHER` | the outcome (gestational age, preterm yes/no) and a few background variables |
| `GW14` | questionnaire answered around pregnancy week 14 |
| `GW24` | questionnaire answered around week 24 |
| `GW34` | questionnaire answered around week 34 |

- The files are joined on the `ID` column. The script stops if any ID is repeated or
  if the files don't contain exactly the same IDs.
- **Missing answers are stored as `#NULL!`** (left over from an SPSS export). These are
  turned into proper "missing" values. If any other unexpected text shows up in a
  column, the script stops instead of guessing.
- The `preterm` column is only used as a check: it must agree with
  "gestational age < 37" for every woman. It is never given to the model, because it
  *is* the answer.

## 2. Deciding *when* the prediction is made

A prediction is only useful if it is made **before** the birth, using information
that actually exists at that moment. So instead of one model, there are three
"landmark" models:

| Model | Uses | Who is included |
|---|---|---|
| Week 14 | background variables + week-14 questionnaire | women who answered the week-14 questionnaire |
| Week 24 | the above + week-24 questionnaire | women still pregnant after week 24 who answered the week-24 questionnaire |
| Week 34 | the above + week-34 questionnaire | women still pregnant after week 34 who answered the week-34 questionnaire |

Two rules make this work:

1. **Only women still pregnant at the landmark are included.** It makes no sense
   to "predict" a birth that has already happened.
2. **Only women who answered that week's questionnaire are included**
   ("answered" = at least half of its questions filled in). This matters because
   *skipping* the week-34 questionnaire is strongly linked to giving birth early:
   77% of babies born before week 34 have no week-34 questionnaire, against 30% of
   babies born at term. The earlier pipeline let the model see "this questionnaire
   is missing", which quietly told it the answer. A woman who skips the week-34
   questionnaire would in practice be scored by the week-24 model instead.

Missing answers in *earlier* questionnaires are allowed. They happened before the
prediction time, so they are fair information.

## 3. Which variables are used (allow-list)

Nothing goes into the model unless it is on an explicit list. The earlier pipeline
did the opposite (it used everything except one column), which let in variables
recorded at birth that give away the outcome.

- **Background variables** (from the `OTHER` file): `per5_rp1mo`, `per19_8_rp1mo`
  (two week-14 questionnaire items), `ABMI` (mother's BMI), and
  `tupakointi_ra_mo` (smoking).
- **Smoking has 4 categories with no natural order**, so it is split into one yes/no
  column per category ("one-hot"), instead of being treated as a number from 1 to 4.
- **Questionnaire items** (hassles, quality of life, sleep, symptoms, depression,
  pregnancy anxiety, alexithymia, relationship, and so on) are used as numbers. The
  answers are on ordered scales (for example 0 = never … 3 = often), so the order is kept.
- **Left out for now:** `PE` (pre-eclampsia) and `rdiago244` (a register
  diagnosis). We don't know *when* in pregnancy these are recorded. Pre-eclampsia is
  usually diagnosed late and is itself a common reason for delivering early, so it
  may partly contain the answer. They can be switched on with `--include-uncertain`
  once the codebook confirms their timing.
- **Not present in this data at all:** the birth-time variables (`syntyma1`,
  `syntyma2`, `SGAC`) that drove the earlier model's results.

## 4. Setting aside a test set

- 20% of women are put aside as a **test set before anything else happens**. The
  split keeps the same share of preterm births in both parts ("stratified").
- The same test women are used for all three landmark models.
- The test set is looked at **once**, at the very end, after every choice has been
  made. The earlier pipeline reported test results at every round of changes,
  which makes the final number look better than it really is.

## 5. Cleaning steps that are learned from the training data only

Some steps need to "look at" the data to decide what to do. These are always
decided using the training rows only, never the rows being scored:

- **Drop a question if more than half of the training rows left it blank.**
- **Drop a question if everyone gave the same answer** (it carries no information).
- **No filling-in of missing values for XGBoost.** XGBoost handles blanks itself:
  at each split it learns which side blanks should go to.
- For the **ridge regression baseline**, blanks are filled with the training median,
  and each column is rescaled to mean 0, SD 1 (again using training rows only).

Things that were deliberately **not** done:

- **No target encoding.** Almost every column is already a number on an ordered
  scale, so there is nothing that needs encoding, and target encoding is an easy
  way to leak the answer.
- **No missing-value flag columns** (see step 2 for why these leaked).
- **No PCA.** Trees work fine on the raw items, and the items stay readable in the
  feature-importance table.
- **No up-weighting of preterm births.** Kept simple for a first honest model. It
  can be added later and compared.

## 6. Choosing XGBoost settings fairly

- 20 random combinations of settings (tree depth, learning rate, regularisation, …)
  are tried.
- Each one is scored with **5-fold cross-validation repeated 3 times** on the
  non-test data (15 fits per setting). Each fold keeps the same share of preterm
  births.
- "When to stop adding trees" is decided on a small slice (15%) carved out of each
  fold's **training** rows, never on the fold being scored. (The earlier pipeline
  used the same validation set to stop training, pick weights and pick settings,
  so its validation score was too optimistic.)
- The setting with the lowest average error in days (MAE) wins. The final model is
  then trained on all non-test data, with the number of trees set to the median
  of what the folds chose.

## 7. What is reported

All on the untouched test set, for each landmark:

| Measure | Meaning |
|---|---|
| MAE | average error, in weeks |
| RMSE, R² | error measures that punish large misses more |
| MAE preterm / MAE term | average error separately for preterm and term babies |
| AUROC | how well the predicted length ranks preterm babies below term babies (0.5 = coin flip, 1 = perfect) |
| PR-AUC | same idea, but focused on the rare preterm group; compare it to the preterm rate (what random guessing gets) |
| Sensitivity / specificity at "predicted < 37 weeks" | how many preterm babies the model actually flags if you read its prediction literally |
| 95% CI | uncertainty from resampling the test set 2,000 times; the test set has only about 30 preterm babies, so these intervals are wide |

Two simple comparisons are always shown next to XGBoost:

- **Median**: predict the same number (the training median) for everyone. XGBoost
  has to beat this to be worth anything.
- **Ridge regression**: a plain linear model on the same variables.

The cross-validated scores on the non-test data are reported too, since they rest
on many more women than the test set.

## 8. Output files

```
finnbrain/results/
  summary.csv                    all models x all landmarks, all measures
  config.json                    every setting + package versions
  figures/test_pred_vs_true.png  predicted vs true, one panel per landmark
  figures/feature_importance.png top 20 variables per landmark model (see below)
  week14/ week24/ week34/
    result.json                  numbers, chosen settings, how many women at each step
    cv_search.csv                every setting tried and its CV score
    test_predictions.csv         per-woman test predictions (with ID)
    dev_oof_predictions.csv      cross-validated predictions on the non-test women
    feature_importance.csv       which variables the final model leaned on
```

### Reading the feature-importance plot

- Each bar is a variable's **share of the model's "total gain"**: how much all the
  tree splits on that variable reduced the prediction error, added up, as a
  percentage of the total. Bigger bar = the model leaned on it more.
- Bars are coloured by **when the variable was collected** (background, week 14,
  week 24, week 34). This shows whether a later model actually uses the newer
  questionnaire.
- The panel title says how much of the gain the variables *not* shown account for.
  If that number is large, the model spreads its attention thinly over many items.
- **Caution:** this measures what the model *used*, not what *causes* early birth.
  When several questions measure the same thing (for example the ten EPDS
  depression items), the credit gets split between them in a fairly arbitrary
  way, so a single item can look small even if the topic matters. It is also
  based on the training data, so it says nothing about how well the model does
  on new women. The test-set scores in section 7 answer that.

## 9. Known limitations / things still to check

- **The codebook is needed** to confirm: the meaning and timing of `PE`, `rdiago244`,
  `per5_rp1mo`, `per19_8_rp1mo`, `ABMI` and `tupakointi_ra_mo`; that the negative
  values (-1, -2, -3) in the `hassle…a` items are real answers on a negative-to-positive
  scale and not missing-value codes; and whether some items are reverse-scored
  (this doesn't matter for XGBoost but does if scale totals are built later).
- **No questionnaire dates.** 10 women who gave birth before week 34 still have
  week-34 answers, so some answers may have been filled in after the birth. They are
  excluded here (they weren't pregnant at week 34), but a woman who answered at
  week 35 and gave birth at week 34.5 can't be detected without the dates.
- `tupakointi_ra_mo` comes from a birth register (recorded at delivery). It
  describes smoking during pregnancy, which would normally be known early, but this
  should be confirmed.
- With only about 4.7% preterm births, preterm results on a single test set are
  noisy. Look at the confidence intervals and the cross-validated numbers, not just
  the single test figure.

## Results

*(fill in after the job runs, from the `TEST SET` block at the end of
`finnbrain/logs/finnbrain_xgb_<jobid>.out` or from `finnbrain/results/summary.csv`)*
