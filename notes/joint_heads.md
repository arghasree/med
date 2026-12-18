# Joint training of the router (gate) and the last-layer heads

Write-up of `joint_heads.py`: a mixture of experts on the frozen `mlp_8x2`
trunk, in which the router and the heads get the **same loss** and learn
together. It is compared against the post-hoc logistic routers of
`disagree_heads.py` (see `notes/disagree_heads.md`).

All numbers are pooled over the 5 outer folds of the `main` partition in
`results/auc/config.json` (135 test rows, 27 per fold; preterm = GA < 259 d).
Slurm job `1178363` (`logs/joint_heads_1178363.out`) produced them. Each of the
three runs took about 45 s.

## 1. Question

In `disagree_heads.py` the pipeline runs in two stages:

1. K = 4 heads are trained winner-take-all (WTA) on the base model's hard rows.
2. Only afterwards is a logistic-regression router fitted. It chooses a head
   from the head predictions, with or without x.

The router never shapes the heads, and the heads never adapt to the router.
Training a router on `w1 h1 + w2 h2 + ...` with the heads frozen is still
post-hoc gating, which is a learned stacking of fixed experts. The question was:

> If the gate and the heads are trained jointly, end to end on one loss, do the
> heads specialise to what the gate can route, and does that close the gap
> between the deployable router (about 17 to 18 d) and the oracle (about 7 d)?

## 2. Construction

### 2.1 Model

Per outer fold, the base model is the same as in `disagree_heads.py`:
`mlp_8x2`, width 8, depth 2, dropout 0.3, Adam 1e-3, 15% inner validation,
early stopping. Its output layer is split into a trunk `z(x)` and a readout
`(w0, b0)`. On top of that:

```
w(x)   = softmax(g(x))                         gate, (n, K)
p_k(x) = z(x) · (w0 + Δw_k) + (b0 + Δb_k)      heads, as in disagree_heads.py
```

- **Gate `g`:** linear by default (`--gate-hidden 0`). Its input is x
  (`--gate-input x`), or else z or [x, z].
- **Heads:** frozen `w0, b0` plus a learned delta for each head (`--delta both`
  trains both Δw and Δb).
- **Trunk:** frozen by default (`--trunk frozen`). Dropout is off during the
  mixture fit.

### 2.2 Loss: three mixing rules (`--mix`)

| `--mix` | fit term | behaviour |
|---|---|---|
| `output` | `\| Σ_k w_k p_k − y \|` | **Cooperative.** Only the blend must be right, so no single head has to be. This is the literal `w1 h1 + w2 h2 + ...` form. |
| `expected` | `Σ_k w_k \| p_k − y \|` | **Competitive.** Each head is scored on its own, and the gate is pushed toward the best head for each row. |
| `nll` | `−log Σ_k w_k exp(−\|p_k − y\| / s)` | **Competitive, softer.** This is the Jacobs et al. (1991) mixture likelihood with Laplace experts, s = 7 d (`--laplace-scale`). |

Two further terms are added:

- **Load balance:** `+ β · (K · Σ_k mean_i(w_ik)² − 1)`, with β = 0.1
  (`--balance`). The term is 0 at uniform usage and K − 1 at collapse. It stops
  the gate from putting all its weight on one head early.
- **Disagreement bonus (optional):** `− λ · capped pairwise head disagreement`
  (`--joint-disagree`, default 0, so it was off in these runs).

The loss is backpropagated into the gate and the heads, and also into the
trunk with `--trunk trainable`.

### 2.3 Variants (same base model, same fold, same gate seed)

| Variant | Heads | Gate | What it isolates |
|---|---|---|---|
| `wta_routed_logit_scores[_x]` | WTA heads from `disagree_heads.py` (hard rows, λ = 0.5, frozen trunk) | post-hoc multinomial LR | the incumbent |
| `gate_only` | the same WTA heads, **frozen** | trained on the mixture loss | "train the router on w·h" with fixed heads |
| `joint_warm` | start from the WTA heads, then trained | trained jointly | adds the heads' ability to move |
| `joint_cold` | base readout + N(0, 0.05²) noise on the deltas (breaks symmetry) | random init, trained jointly | shows what WTA pre-training contributes |

Comparing `gate_only` with `joint_warm` shows the effect of letting the heads
move. Comparing `joint_warm` with `joint_cold` shows the effect of the WTA
pre-training. `set_seed(seed + 17)` before each variant gives every variant the
same initial gate.

### 2.4 Training details

- **Rows:** the gate has to route every test row, so every mixture variant is
  trained on **all** of the fold's training rows (91 per fold). The WTA heads
  keep their hard-row training (21 to 39 hard rows per fold).
- **Optimiser:** Adam, full batch, 500 epochs (`--mix-epochs`), with separate
  parameter groups:
  - gate: lr 1e-2, weight decay 1e-3
  - head deltas: lr 1e-2
  - trunk (only when trainable): lr 1e-3
- **Checkpoint:** each variant keeps the epoch with the lowest **inner-validation
  soft MAE** (17 rows). This is the same inner split the base model
  early-stopped on, never the test fold.
- **Head ordering:** within each fold and variant, heads are re-sorted by mean
  training prediction, so head 0 is always the lowest-GA head. Pooling "head k"
  across folds therefore pools the k-th ranked head, not the same function.

### 2.5 Scoring

Each variant is scored three ways:

- `_soft`: `Σ_k w_k p_k`. Deployable.
- `_hard`: the head with the largest gate weight. Deployable.
- `_oracle`: the head nearest the true GA. This is a ceiling, since it needs y.

Diagnostics written for each fold and variant:

- how often the gate's top-1 head agrees with the oracle head
- the majority-class rate of the oracle head
- the number of heads used
- the normalised gate entropy (0 = hard routing, 1 = uniform)
- the best epoch
- per-head usage on preterm and term test rows

### 2.6 What was run (`run_joint_heads.sh`)

```bash
COMMON="--folds-from results/auc/config.json --heads 4 --gate-input x --balance 0.1 --mix-epochs 500"
for MIX in output expected nll; do
    python joint_heads.py $COMMON --mix $MIX --out results/joint_$MIX
done
python plots_joint_heads.py --dirs results/joint_output results/joint_expected results/joint_nll --theme both
python plots_joint_heads.py --dirs results/joint_expected --theme both
python plots_joint_heads.py --dirs results/joint_nll --theme both
```

Environment: `StdEnv/2023 python/3.11 scipy-stack/2025a` + `BGD_venv`, 1 GPU,
4 CPUs, 8 GB, account `aip-guzdial`. All other settings were left at their
defaults: trunk frozen, linear gate on x, `--joint-disagree 0`, seed 0.

## 3. Results

### 3.1 Overall test MAE (days, mean ± SD over 5 folds; accuracy = side of 259 d)

Reference rows are the same in every run:

| System | MAE | Acc |
|---|---|---|
| base `mlp_8x2` | 18.51 ± 2.13 | 0.541 |
| global median (constant) | 16.16 ± 1.40 | 0.681 |
| WTA heads, plain average | 20.58 ± 2.67 | 0.452 |
| WTA + LR router on scores | 17.25 ± 0.40 | 0.681 |
| WTA + LR router on scores + x | 18.47 ± 2.56 | 0.696 |
| WTA oracle (ceiling) | 6.98 ± 1.20 | 0.963 |

Mixture variants:

| Variant | `output` soft | `output` hard | `expected` soft | `expected` hard | `nll` soft | `nll` hard |
|---|---|---|---|---|---|---|
| `gate_only` | 16.17 ± 2.44 | 30.79 ± 6.95 | 16.32 ± 2.41 | 18.03 ± 3.25 | 16.91 ± 1.66 | 17.22 ± 0.83 |
| `joint_warm` | 16.04 ± 3.54 | 53.30 ± 29.94 | 16.05 ± 1.94 | **15.52 ± 1.73** | 16.32 ± 2.25 | 16.17 ± 3.75 |
| `joint_cold` | 16.12 ± 3.37 | 45.95 ± 23.92 | 16.63 ± 1.90 | 16.13 ± 1.75 | **16.03 ± 2.26** | 16.66 ± 2.22 |

Oracle ceilings (MAE):

| Variant | `output` | `expected` | `nll` |
|---|---|---|---|
| `gate_only` (= WTA heads) | 6.98 | 6.98 | 6.98 |
| `joint_warm` | 23.78 ± 20.69 | 10.45 ± 3.37 | **6.20 ± 1.09** |
| `joint_cold` | 20.14 ± 12.62 | 13.75 ± 2.33 | 6.93 ± 1.38 |

Accuracy of the better deployable variants: `expected` joint_warm hard 0.726,
`nll` joint_warm hard 0.748, `output` joint_warm soft 0.733. The global
median's 0.681 is the "all term" rate.

### 3.2 Per fold (soft MAE, days)

| Fold | base | WTA + LR(x) | out: gate_only / warm / cold | exp: gate_only / warm / cold | nll: gate_only / warm / cold |
|---|---|---|---|---|---|
| 0 | 15.7 | 15.2 | 14.8 / 14.0 / 14.1 | 16.0 / 15.3 / 16.7 | 14.9 / 15.5 / 13.7 |
| 1 | 19.4 | 19.3 | 15.0 / 16.1 / 18.4 | 15.9 / 15.7 / 18.5 | 17.0 / 16.7 / 17.1 |
| 2 | 20.9 | 22.2 | 20.1 / 21.2 / 20.7 | 20.4 / 18.6 / 17.3 | 19.1 / 19.7 / 18.9 |
| 3 | 16.9 | 18.2 | 17.0 / 17.1 / 15.1 | 15.4 / 17.2 / 17.3 | 15.8 / 16.1 / 16.6 |
| 4 | 19.6 | 17.5 | 13.9 / 11.8 / 12.4 | 14.0 / 13.4 / 13.4 | 17.8 / 13.5 / 13.7 |

The mixtures beat the base in most folds, and fold 4 gains the most (about
6 to 8 d). Fold 2 is hard for every system.

### 3.3 What the diagnostics say

**`output` (cooperative): the gate stays uniform and the heads spread apart.**
- Mean normalised gate entropy is 0.83 to 0.99, so the gate is close to
  uniform. Preterm and term usage per head differ by at most about 0.03.
- With near-uniform weights, the blend is roughly the head average, so the
  heads are free to move to extremes that cancel. For example, the
  `joint_warm` fold-2 head means are 145 / 195 / 354 / 378 d.
- As a result `_soft` is fine (about 16 d), but `_hard` (46 to 53 d) and the
  joint oracles (20 to 24 d, SD 13 to 21) are poor. No individual head is a
  sensible predictor.
- Best epochs are often very early (2 to 128), so on the inner-val set the
  training did not improve on the starting blend by much.
- The cooperative loss yields an ensemble average, not a router.

**`expected` (competitive): the heads collapse to the median.**
- In `joint_cold`, all four heads end up at about 251 to 273 d, with
  per-fold spreads of 1 to 16 d. `joint_warm` does the same apart from
  fold 1 (233 vs about 270) and fold 2 (240 vs about 265).
- Under an MAE-per-head loss on all rows, the easiest optimum is for each head
  to sit near the (term-heavy) median. The gate then has nothing to choose
  between: entropy is 0.94 to 1.0 in the joint variants.
- That is why hard ≈ soft ≈ global median (15.5 to 16.6), and the oracle
  degrades from 7.0 to 10.5 (warm) and 13.8 (cold).
- `gate_only` keeps the WTA heads, so its gate does become sharper
  (entropy 0.57 to 0.81). It leans on head 2, with term usage 0.53, but top-1
  agreement with the oracle is 0.52 to 0.74. That is roughly the
  majority-head rate, so the gate is mostly picking the most common winner.

**`nll` (Jacobs mixture likelihood): the heads stay diverse, but the gate still can't route.**
- This is the only rule that keeps specialised heads under joint training.
  `joint_warm` heads sit at about 195 / 238 / 268 / 276 d in every fold, and
  the oracle **improves** to 6.20 ± 1.09 d, below the WTA oracle's 6.98.
  `joint_cold` also reaches 6.93 without WTA pre-training.
- The gate is sharper here, with entropy 0.54 to 0.94, and moves in the right
  direction:
  - `joint_warm` head 1 (about 238 d) gets 0.35 of the weight on preterm rows
    against 0.17 on term rows.
  - head 3 (about 276 d) gets 0.32 on preterm rows against 0.45 on term rows.
- But the split is far too weak to deploy. Top-1 agreement with the oracle is
  0.37 to 0.70 for `joint_warm` and 0.19 to 0.63 for `joint_cold`, and soft
  and hard MAE stay at about 16 d.

**`gate_only` against the post-hoc LR router.** With the same frozen WTA heads,
a gate trained on the mixture loss reaches 16.2 to 16.9 soft. That beats the
post-hoc LR routers (17.2 / 18.5), but only because the soft blend shrinks
toward the middle heads. It does not route any better.

## 4. Conclusion

- **Joint training did not close the router gap.** The best deployable
  variants are:
  - `expected` joint_warm hard: 15.52 ± 1.73
  - `nll` joint_cold soft: 16.03 ± 2.26
  - `output` joint_warm soft: 16.04 ± 3.54

  All of these are within noise of the **global median (16.16 ± 1.40)**, even
  though they all beat the base (18.5) and the post-hoc WTA routers
  (17.2 / 18.5).
- **The gain over the base is mostly shrinkage toward the median, not routing.**
  Gate entropies stay high, and top-1 agreement with the oracle is around the
  majority-head rate.
- **The mixing rule decides what the heads become.**
  - `output`: the heads turn into an ensemble whose members cancel.
  - `expected`: the heads collapse to the median.
  - `nll`: the heads stay specialised. This is the only rule where joint
    training *improved* the heads, giving an oracle of 6.2 d.
- The bottleneck is still the gate. From x alone (a linear gate on 23
  features, 91 training rows), it cannot tell which GA mode a row belongs to.
  This matches the `disagree_heads.py` finding that the logistic router can't
  either.

## 5. Caveats and loose ends

- **Small n:** only 5 folds of one partition and one seed. The inner-val
  checkpoint uses 17 rows, so the best-epoch choice is noisy, as the
  early best epochs under `output` show. The other 10 partitions
  (`rep0`..`rep9`) in `results/auc/config.json` were not run.
- **Only the default configuration was run.** The script supports these
  options, but none were tried:
  - `--trunk trainable`: joint variants also move the trunk
  - `--gate-input z|xz`: gate on the latent, or on x and the latent
  - `--gate-hidden 8`: non-linear gate
  - `--joint-disagree > 0`: disagreement bonus during the mixture fit
  - `--balance` other than 0.1, `--laplace-scale` other than 7 d, and
    `--heads` other than 4

  The most promising next steps are `nll` combined with a richer gate
  (`--gate-input xz --gate-hidden 8`), and `nll` with `--trunk trainable`,
  since `nll` is the only rule that keeps useful heads.
- **Head identity is only a rank.** Head k means different functions in
  different folds, so pooled per-head usage is a rank-level summary.
- **`gate_only_oracle` = `wta_oracle` by construction**, since the heads are
  frozen. It is not an independent result.
- **The mixtures train on all rows, while the WTA heads train on hard rows
  only.** The comparison is therefore between two pipelines, not a
  like-for-like swap of the router alone.
- **Process note:** in the session that wrote the code, a shell command
  accidentally started an empty `python3` on the login node for a moment. It
  ran no script. Everything else was written without execution and run by the
  user via `sbatch run_joint_heads.sh`.

## Files

| Path | What |
|---|---|
| `joint_heads.py` | Experiment: base fit, WTA heads + post-hoc LR routers, and the 3 mixture variants per fold |
| `plots_joint_heads.py` | Figures; reads CSVs only and refits nothing |
| `run_joint_heads.sh` | Slurm script: 3 `--mix` runs + plots |
| `results/joint_{output,expected,nll}/` | For each run: `systems.csv`, `systems_summary.csv`, `training_dynamics.csv`, `test_predictions.csv`, `gate_summary.csv`, `router_diagnostics.csv`, `fold_summary.csv`, `config.json` |
| `results/joint_*/figures{,_dark}/` | Figures listed below |
| `logs/joint_heads_1178363.{out,err}` | Job log |

Figures (light and dark; most come with a CSV of the numbers behind them):

| Figure | What it shows |
|---|---|
| `jh_mae_ladder` | Every system's test MAE, coloured by variant |
| `jh_paired` | Per-fold soft MAE of base / WTA router / each variant |
| `jh_dynamics` | Loss, inner-val soft MAE and gate entropy per epoch |
| `jh_gate_usage` | Mean gate weight per head, preterm vs term |
| `jh_gate_vs_ga` | Each head's gate weight against true GA |
| `jh_pred_vs_true` | Soft prediction against true GA |
| `jh_mix_compare` | `output` vs `expected` vs `nll`, soft and hard MAE side by side (only in `results/joint_output/figures*`) |
