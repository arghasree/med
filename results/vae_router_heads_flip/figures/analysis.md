# VAE-routed three-head model: analysis

base loss balanced; heads 0-2 on the frozen trunk, WTA on the base model's misclassified rows, head 0 also on the easy rows; VAE 16->2 on preterm training rows, p(term) < 0.5 -> head 1/2.

## Training phase

- Hard rows (original model wrong at tau) per fold: 45.0 of 91 training rows, 2.0 preterm and 43.0 term.
- Rows each head trained on (summed over folds): head 0: 135 preterm + 114 term, head 1: 10 preterm + 17 term, head 2: 0 preterm + 179 term.
- The hard rows alone, by final WTA winner: head 0: 0 preterm + 19 term, head 1: 10 preterm + 17 term, head 2: 0 preterm + 179 term.
- Heads alive at the end (won >= 1 training row): 3, 3, 3, 3, 3 per fold. A head stuck at 0 rows means WTA collapsed onto the others (raise --init-noise or --wta-eps).
- Head 0 moved from the original model by 5.11 d on average on the test rows.

## Router

- train: accuracy 0.684, preterm recall 0.621, term recall 0.713, balanced 0.667, AUC 0.769
- val: accuracy 0.647, preterm recall 0.480, term recall 0.727, balanced 0.604, AUC 0.700
- test: accuracy 0.615, preterm recall 0.442, term recall 0.693, balanced 0.567, AUC 0.592

A large train-vs-test gap here means the classifier overfit the ~30 preterm rows per fold.

## Test phase: who goes where

- Oracle: head 0: 16 preterm + 19 term, head 1: 25 preterm + 5 term, head 2: 2 preterm + 68 term.
- Actual (VAE + coin): head 0: 24 preterm + 64 term, head 1: 7 preterm + 16 term, head 2: 12 preterm + 12 term.
- Perfect classifier + coin: head 0: 0 preterm + 92 term, head 1: 25 preterm + 0 term, head 2: 18 preterm + 0 term.
- The routed head equals the oracle head on 28.1% of test rows (25.2% with the true label). Chance with 3 heads is ~33%.
- The oracle picks head 0 for 37.2% of preterm and 20.7% of term test rows. The rule sends term rows to head 0; if the oracle prefers head 0 more for the preterm rows, the routing direction is the wrong way round for these heads (try --flip-routing).

## Systems (pooled test rows; ± = sd of the per-fold MAE)

| system | MAE | MAE preterm | MAE term | bias | sens | spec |
|---|---|---|---|---|---|---|
| oracle | 7.01 ± 1.3 | 9.46 | 5.87 | +0.5 | 0.95 | 0.96 |
| global_median | 16.16 ± 1.4 | 36.67 | 6.57 | +9.0 | 0.00 | 1.00 |
| vae_router_best12 | 16.18 ± 4.0 | 15.78 | 16.36 | -4.5 | 0.74 | 0.59 |
| head2 | 17.36 ± 2.1 | 36.87 | 8.25 | +12.9 | 0.05 | 0.99 |
| heads_avg | 18.02 ± 2.6 | 20.18 | 17.01 | -4.6 | 0.65 | 0.51 |
| trueclass_best12 | 18.46 ± 4.4 | 13.74 | 20.66 | -10.4 | 0.81 | 0.38 |
| vae_router_avg12 | 19.67 ± 2.2 | 19.40 | 19.80 | -6.6 | 0.67 | 0.42 |
| head0 | 19.98 ± 1.4 | 18.53 | 20.66 | -8.7 | 0.79 | 0.38 |
| base | 21.17 ± 1.8 | 15.73 | 23.72 | -12.9 | 0.86 | 0.26 |
| trueclass_router | 21.63 ± 4.7 | 23.70 | 20.66 | -7.0 | 0.58 | 0.38 |
| vae_router | 21.85 ± 2.3 | 22.54 | 21.53 | -6.4 | 0.56 | 0.43 |
| random3 | 24.52 ± 3.2 | 28.08 | 22.86 | -4.4 | 0.42 | 0.48 |
| head1 | 28.22 ± 6.7 | 15.49 | 34.17 | -18.1 | 0.86 | 0.20 |

## Where the gap goes

- System vs original model: +0.68 d (vs head 0 alone +1.87 d).
- System vs oracle: +14.84 d.
  - routing rule (class -> head 0 / best of 1,2 vs free choice of 3): +11.44 d
  - coin flip, given the true label: +3.17 d
  - VAE classifier errors, given the coin: +0.22 d
- Coin flip spread over draws: vae_router 21.04 ± 0.78 d; replacing the coin by the mean of heads 1, 2 gives 19.67 d.

## Reading guide

- If `head0` beats `base`, training head 0 jointly helped on its own; if `vae_router` does not beat `head0`, the extra heads + router add nothing over the retrained base.
- If heads 1 and 2 win mostly preterm hard rows in training but the rule sends VAE-term rows to them, they are being used on the population they were not trained on.
- 135 rows, 5 folds: differences under ~1 sd of the per-fold MAE are not distinguishable from fold noise.
