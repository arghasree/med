# Cascade router: 3-candidate cascade + learned sequential router

Code: `/scratch/arghasre/olson/cascade_router/` (package, run as `python -m cascade_router.<module>` from `/scratch/arghasre/olson`).
Status (2026-10-22): **code written, nothing run yet** — not even a syntax check (no Python on the login node).
Smoke tests T1–T11 have not been run; that is the next step.

## What it does

| Stage | What | Where |
|---|---|---|
| A | Backbone + head 0, class-balanced asymmetric loss around tau = 259 d (omega = 1.5, R = 1.5), early stopping on val loss, then frozen | `stages.train_stage_a` |
| B | Heads 1, 2 on the frozen Z, relaxed winner-take-all against frozen head 0 (winner weight 1 - EPS_WTA, others EPS_WTA/2), early stopping on val oracle MAE over {0,1,2} | `stages.train_stage_b` |
| OOF | Stratified (preterm/term) 5-fold over train: A+B on K-1 folds, predict Z / YHAT on the held-out fold → ROUTER_TRAIN. A+B once on the full train split → val/test predictions | `stages.build_cascade_data` |
| C | Router = sequential tournament (h0 vs h1, winner vs h2), one shared match judge g_theta. Modes: `rloo` (REINFORCE + leave-one-out baseline, M = 8), `exact` (enumerate the 4 paths), `supervised` (baseline for P8), `rloo_explore` and `exact_entropy` (exploration-first, see below) | `router.py` |
| D | Greedy routing eval (switch if p > 0.5), MAE overall / preterm / term, per-sample CSVs, 5 seeds mean ± sd, plots P1–P11 | `run.py`, `plots.py` |

Router judge features (context = standardised X by default, see `--router_ctx`): `[ctx, yhat_champ, yhat_chal, diff, |diff|, id_emb(champ), id_emb(chal)]` → MLP(64) → sigmoid. Last-layer bias zeroed (p ≈ 0.5 at init).
Rewards in raw days: `-|yhat - y|` (`--reward_fn abs`) or minus the Stage A loss (`asym`).
Training: Adam lr 1e-3, wd 1e-4, B = 32, entropy beta 0.01 → 0 linearly over 100 epochs (RLOO only), grad clip 1.0, early stopping on val greedy MAE (patience 30, ties broken by val expected MAE).

## Exploration-first schedule (added 2026-10-22)

Two extra router modes, alongside the original ones (which are unchanged, so P8 compares all five):

| Mode | What |
|---|---|
| `rloo_explore` | RLOO with rollouts drawn from a behaviour policy `b_t = (1 - eps) p_theta + eps q_t`, importance-weighted back to `p_theta` |
| `exact_entropy` | exact objective minus `beta * mean(H_path)` (entropy over the 4 paths), same schedule, beta in days per nat |

- **Uniform over heads, not actions**: `q_t = 1/(t+1)` → q_1 = 1/2, q_2 = 1/3 → each head wins 1/3 under pure exploration (a 50/50 per match would give head 2 a 50% share).
- **IS**: `rho = exp(sum_t [log pi_theta(a_t) - log b_t(a_t)])`, clamped at `RHO_MAX = 10`, detached. Loss `-(rho * adv * logp).mean() - beta * ent.mean()`. The leave-one-out baseline stays unbiased under IS (it never uses sample i's own action). With T = 2, rho is bounded anyway (≤ 6 at eps = 1, ≤ 4 at eps = 0.5), so in practice the clamp never bites and the estimator is unbiased. eps = 0 skips the IS term entirely, so rho is exactly 1 and the loss is bit-identical to plain `rloo` (checked by S2).
- **ADV_NORM** (default on for `rloo_explore`): advantages divided by their batch std.
- **Schedule** (`router.explore_schedule`), E = `router_epochs`:
  - eps: `EPS_START` (1.0) for the first `EPS_HOLD` (10%) of epochs, then linear to `EPS_END` (0.0) at `EXPLORE_FRAC` (30%).
  - beta: `BETA_START × max(0, 1 - epoch / (EXPLORE_FRAC·E))`, i.e. linear to 0 over the whole window starting at epoch 0 (no hold — literal reading of the spec). `BETA_START` = 0.05 with ADV_NORM, else 1.0 days/nat; `exact_entropy` always uses 1.0.
  - Checkpoint selection and the patience counter start only once epoch ≥ `EXPLORE_FRAC·E`. If training ends inside the window, the final weights are kept.
- **Logged per epoch** (`logs.json` → `router.<mode>.<seed>`): eps, beta, selecting, val path entropy, train rollout entropy, behaviour head fractions (`beh_frac_k`, rollout modes only), greedy val head fractions, mean / max rho, ESS / (B·M) averaged over batches, val greedy MAE.
- **Gradient check** in `run.py` also runs IS-RLOO at init for eps ∈ `--gc_is_eps` (0.5, 1.0); shown in P2.
- Flags: `--eps_start --eps_end --explore_frac --eps_hold --rho_max --adv_norm --beta_start_norm --beta_start_days`.

## Files

| File | Contents |
|---|---|
| `config.py` | `Cfg` dataclass; every field is a CLI flag (`--eps_wta`, `--head_init`, `--train_on`, `--random_order`, `--reward_fn`, `--router_ctx`, ...) |
| `data.py` | `load_splits`: `synthetic`, `.npz` (X_/y_ train/val/test), or `.csv` (split + target column) |
| `losses.py` | `CBAsymLoss` — **assumed definition**, see below |
| `models.py` | `BaseModel`, `LinearHead`, `MLPHead`, `Cascade`, `SwitchPolicy` |
| `stages.py` | Stage A, Stage B, stratified k-fold, OOF builder |
| `router.py` | rollout, `rloo_loss`, `enumerate_paths` / `exact_J` / P_win, supervised loss, greedy eval, `train_router`, `grad_check` |
| `run.py` | end-to-end driver |
| `plots.py` | P1–P11, reads only the per-sample CSV + `logs.json` + `summary.csv` |
| `smoke_tests.py` | T1–T11 (plain runner or pytest) |
| `jobs/smoke.sbatch`, `jobs/train.sbatch` | Slurm jobs, 1x L40S |

## How to run

```bash
mkdir -p /scratch/arghasre/olson/logs              # Slurm will not create it
sbatch cascade_router/jobs/smoke.sbatch            # T1–T11 on GPU; must all PASS
sbatch cascade_router/jobs/train.sbatch --data <splits.npz|table.csv> --run_name <name>
python -m cascade_router.plots --run_dir runs/<name> --plot_dir plots/<name> [--mode rloo --seed 0]   # redraw only
```

Outputs: `runs/<name>/` → `config.json`, `logs.json`, `summary.csv`, `summary_agg.csv`, `per_sample_<mode>_seed<s>.csv`, model state dicts. Plots → `plots/<name>/` (PNG + PDF).
Per-sample CSV columns: `i, split, fold_id, Y, yhat_0..2, wta_assign, oracle_head, router_head, P_win_0..2, p_match1, p_match2, router_err, oracle_err, base_err, z_0..z_{d-1}`.

## Assumptions to check

- **Stage A loss**: `L = w(y) * |e| * (omega if prediction is on the wrong side of 259 else 1)`, with inverse-frequency class weights, preterm × R, normalised to mean 1. Swap in the real loss if it differs (`loss(yhat, y) -> per-sample`).
- **Data**: not wired to the existing loader or to the folds in `results/auc/config.json`; the pipeline does its own stratified 5-fold.
- **`mlp_8x2`** read as 2 hidden layers of width 8 → Z is 8-d.

## Design decisions beyond the spec

- **Canonical head labels** (`--canon_heads`, default on): after Stage B, head 1 = the head with the lower mean prediction. Without this, "head 1" can mean different things in different fold runs and the router's head-ID embedding gets scrambled.
- **Antithetic init noise** (`--antithetic`, default on): head 2 gets the negative of head 1's noise, so they start on opposite sides of head 0 → less collapse risk.
- **Z misalignment caveat**: OOF Z comes from 5 different fold backbones; val/test Z from the full-train backbone. These are not the same coordinate system. Because of this, **the default is now `--router_ctx x`** (standardised raw input, train-split stats) — a deviation from the spec, which used Z. `--router_ctx z` restores the spec behaviour. The P9 PCA still uses Z, so the caveat still applies there.
- **Supervised baseline** (spec only named it): same network, teacher-forced BCE on "challenger has the higher reward", weighted by |reward gap| (`--sup_weighted`).
- `logsigmoid` instead of `log(p + eps)`; entropy bonus only in RLOO mode.
- `wta_assign` = argmin of the Stage B loss under the full-train heads → train rows only; P3 panel (a) shows "n/a" on test.
- Train expected MAE is computed as `P_win · |err|` (equals `-mean exact_J` for the abs reward, still correct for asym).
- Gradient check PASS = cosine > 0.99 at the largest M **and** log-log slope of rel. error vs M in (-0.8, -0.3). Run at init and after `--gc_train_epochs` (20) exact epochs, on a fixed batch of `--gc_batch` (64) rows, seed 0 only by default.

## GPU changes (second pass)

- `--device` default `auto` (cuda if visible); explicit `cuda` with no GPU → error.
- All random draws use CPU generators and are moved to the device → same seed, same draws on CPU and GPU.
- `P_win` uses a one-hot sum instead of `scatter_add` (deterministic on CUDA). `CUBLAS_WORKSPACE_CONFIG=:4096:8` set in `__init__.py`.
- Smoke tests take `--device`; deterministic mode is `warn_only`, so a non-deterministic CUDA op warns (and would show up as a T9 failure).
- Job scripts: `--gres=gpu:l40s:1` (replaced `--gpus=1`, per cluster policy), account `aip-guzdial`, env `StdEnv/2023 python/3.11 scipy-stack/2025a` + `BGD_venv`, output to `/scratch/arghasre/olson/logs/`, and a fail-fast `nvidia-smi` + `torch.cuda.is_available()` check.
- Expectation: the models are tiny, so the GPU probably won't speed most stages up (only the M = 4096 gradient check benefits). A quarter GPU (`--gres=gpu:l40s:4:1`) is likely enough; compare with `--device cpu` on one seed.

## Smoke tests

| Test | Checks |
|---|---|
| T1 | path probabilities and P_win rows sum to 1 (fixed and random order) |
| T2 | identical YHAT columns → exact gradient ≈ 0, RLOO advantage = 0 (float64) |
| T3 | head 2 always best → exact and RLOO both pick head 2 for > 95% |
| T4 | head 1 best iff z[0] > 0 → router beats every single head |
| T5 | gradient check passes at init and partly trained |
| T6 | head 0 + backbone bit-identical before/after Stage B, no grads |
| T7 | two GA clusters, constant Z → heads 1 and 2 each take one cluster (> 90% purity) |
| T8 | oracle ≤ router ≤ worst-head MAE on ROUTER_TRAIN (also printed per run in `run.py`) |
| T9 | same seed → identical YHAT and P_win |
| T10 | router trains with B = 1 and B = N in all three modes |
| T11 | every plot file (PNG + PDF) is written from a fake CSV/logs |
| S1 | eps = 1 → sampled winner fractions 1/3 each (± 0.02, 30k rollouts), even with p_theta far from uniform |
| S2 | eps = 0 → rho == 1 exactly and the loss is bit-identical to a frozen copy of the old `rloo_loss` |
| S3 | IS gradient check: eps ∈ {0.5, 1.0}, 20 × M = 4096 → cosine with exact gradient > 0.99 |
| S4 | schedule values at epoch 0, inside the hold, the hold boundary, mid-decay, end of window, last epoch |
| S5 | with patience 1, `rloo_explore` and `exact_entropy` never stop inside the window; `selecting` flips exactly at its end |

T3 (planted winner) and T10 (B = 1 / B = N) also cover the two new modes.

## Plots

P1 learning curves (mean ± sd over seeds, per mode) · P2 gradient check vs M · P3 who goes where (WTA / oracle / router, scatter + stacked histograms) · P4 oracle-vs-router confusion (+ by preterm/term) · P5 predicted vs true (base, head 1, oracle, router) · P6 p_switch histograms + reliability · P7 regret vs GA · P8 summary bars · P9 PCA of Z · P10 WTA win-fraction dynamics with collapse flag · P11 head choice by GA bin.
Exploration plots: P12 head-choice fractions vs epoch (sampled behaviour | greedy on val, stacked, eps on a second axis, window shaded) · P13 val path entropy and val greedy MAE vs epoch, all modes · P14 mean / max rho and ESS / (B·M) vs epoch. P8 now has RLOO-explore and exact-entropy bars.
Colors fixed everywhere: head 0 grey, head 1 blue, head 2 orange; dashed line at 259 d on GA axes. Per-split plots for train (OOF) and test.

## Next steps

1. Create `logs/`, run `smoke.sbatch`, fix anything that fails.
2. Confirm or replace the Stage A loss; point `--data` at the real splits.
3. One-seed trial run to calibrate `--time` and compare GPU vs CPU.
4. Full 5-seed run; check P10 for head collapse and P3/P4 for whether the router reproduces the oracle split.
