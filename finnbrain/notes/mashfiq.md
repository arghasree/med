PretermBirth — Overview of Work Done

What the project is about

- This project predicts pregnancy length (gestational age in weeks) from questionnaire and clinical data.
- The main dataset is the FinnBrain cohort (a Finnish birth study).
- The target column is RVKOT_YHD (pregnancy length in weeks).
- "Preterm" is defined as a birth before 37 weeks.
- The goal is both to predict the number and to pay special attention to preterm cases.

Folder structure

- FinnBrain_Dataset/ holds the raw data summaries (summary_full.xlsx, summary_t1.xlsx, etc.) and a y_true file.
- FinnBrain_Mapped_Features/ holds feature-importance results and a Finnish→English variable dictionary.
- FinnBrain_Code_Script_And_Results/ holds dated folders, each a snapshot of code + results over time.
- Professor_Olson_PTB&NPTB_Analysis/ holds a separate notebook analysis for a collaborator (Prof. Olson).

The data itself

- The dataset has roughly 3,500 rows split into train (~2,279), validation (~570), and test (~713).
- After cleaning, about 651 features are used (100 numeric + missingness flags + 451 categorical).
- Columns are typed as numeric or categorical using a summary Excel file.
- Features with more than 50% missing values are dropped.
- Categorical columns are kept only if they have a sensible number of unique values.
- Categorical features are turned into numbers using target encoding.
- Numeric features are median-imputed and standardized (and in some versions reduced with PCA).

Timeline of work (dated snapshots)

Nov 30, 2025 — First neural network attempt

- Built a dense (fully-connected) Keras neural network.
- Used the full FinnBrain data.
- Result was weak: R² = 0.31 (RMSE ≈ 1.41).

Jan 5 & Jan 14, 2026 — PMCTS experiments

- Introduced PMCTS (a Monte-Carlo-Tree-Search style optimizer).
- PMCTS repeatedly mutates the network's weights and keeps the best version.
- Two versions were coded: a simple "local" search and a fuller tree search.

Jan 23, 2026 — Dense model + PMCTS, full pipeline

- Combined the dense model, target encoding, PCA, and PMCTS into one script.
- Validation error looked very low, but the test result was poor.
- Test R² = −0.035, and the model basically predicted the average for everyone (predicted std ≈ 0.0002).
- This showed the neural network was not really learning the signal.

Feb 23, 2026 — Switch to XGBoost

- Moved from neural networks to XGBoost (gradient-boosted trees).
- This was a big improvement.
- Test MAE = 0.947, RMSE = 1.196, R² = 0.507.
- The model now produced varied, meaningful predictions.

Feb 27, 2026 — XGBoost tuning + feature importance

- Added a grid search over XGBoost settings (sampled 80 of 11,664 combinations).
- Best validation MAE ≈ 0.928; test performance stayed around MAE ≈ 0.945.
- Produced feature-importance tables and mapped them back to readable variable names.
- Saved a trained model file (xgboost.json) and diagnostic plots.

April 24, 2026 — Preterm-aware XGBoost (latest)

- Made the model specifically aware of preterm births.
- Added sample weighting so rare preterm cases count more during training.
- Used stratified cross-validation so preterm cases are spread evenly across folds.
- Introduced a hybrid scoring metric that separately tracks preterm error, not just overall error.
- Saves per-patient test predictions with a true/false preterm flag.
- This is the most complete and current version of the pipeline.

Key findings so far

- Neural networks (dense + PMCTS) did not work well here — they collapsed to predicting the mean.
- XGBoost works much better, explaining about half the variance (R² ≈ 0.5).
- The strongest predictors are syntyma1 and syntyma2 (birth-related numeric variables), followed by growth (SGAC), mother's age, and several sleep/anxiety questionnaire items.
- Recent work is focused on not just accuracy overall, but catching preterm cases specifically.

Side analysis (Professor Olson)

- A separate notebook analyzes PTB vs. NPTB (preterm vs. non-preterm) datasets.
- It combines the two datasets, normalizes them, and predicts gestational age.
- It uses a dense Keras model tuned with PMCTS.
- It adds SHAP analysis to explain which features drive each prediction.

---
In short: the work started with neural networks (which underperformed), pivoted to XGBoost (which works, R² ≈ 0.5), and the latest effort tunes XGBoost to specifically handle preterm births, alongside a SHAP-based explainability study for a collaborator.