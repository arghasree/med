"""Smoke tests T1-T11, S1-S6 -- all must pass before any real run. Run inside a job / salloc, not on a login node:

    python -m cascade_router.smoke_tests [--device auto|cpu|cuda]   # or: pytest -q cascade_router/smoke_tests.py
"""
import argparse
import json
import sys
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import plots
from .config import Cfg, resolve_device
from .data import make_synthetic
from .losses import CBAsymLoss
from .models import BaseModel, SwitchPolicy
import torch.nn.functional as F

from .router import (Scaler, T, enumerate_paths, exact_J, exact_loss, explore_schedule, grad_check, greedy_mae,
                     make_orders, make_router_data, p_win_from_paths, rloo_loss, rollout, route_eval, train_router)
from .stages import build_cascade_data, freeze, train_stage_a, train_stage_b
from .utils import seed_everything

TINY = Cfg(seeds=[0], verbose=False, base_epochs=15, base_patience=5, heads_epochs=15, heads_patience=5,
           router_epochs=20, router_patience=10, router_lr=3e-3)  # device "auto" -> cuda if available
DEVICE = TINY.device


def _toy(Y, YH, C, dtype=torch.float32):
    return make_router_data(C, YH, Y, Scaler(C, YH), "abs", None, DEVICE, dtype)


def _planted(n, seed, kind):
    """kind "head2": head 2 always best. kind "feature": head 1 best when z[0] > 0, head 2 otherwise."""
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(n, 4)).astype(np.float32)
    Y = rng.uniform(200, 290, n).astype(np.float32)

    def sgn():
        return rng.choice([-1.0, 1.0], n)

    if kind == "head2":
        YH = np.stack([Y + 20 * sgn(), Y - 15, Y + rng.normal(0, 2, n)], 1)
    elif kind == "feature":
        pos = C[:, 0] > 0
        good, bad = rng.normal(0, 2, n), 25 * sgn()
        good2, bad2 = rng.normal(0, 2, n), 25 * sgn()
        YH = np.stack([Y + 12 * sgn(), Y + np.where(pos, good, bad), Y + np.where(pos, bad2, good2)], 1)
    else:
        raise ValueError(kind)
    return Y, YH.astype(np.float32), C


def _train(mode, dtr, dva, cfg, seed=0):
    seed_everything(seed)
    policy = SwitchPolicy(dtr.C.shape[1], emb_dim=cfg.emb_dim, hidden=cfg.router_hidden, n_steps=T,
                          state=cfg.router_state).to(dtr.Y.device)
    return train_router(policy, dtr, dva, mode, cfg, seed)


def _tiny_pipeline(seed=0):
    splits = make_synthetic(n=500, seed=1)
    cd = build_cascade_data(splits, TINY, seed)
    sc = Scaler(cd["train"]["Z"], cd["train"]["YH"])
    dtr = make_router_data(cd["train"]["Z"], cd["train"]["YH"], cd["train"]["Y"], sc, device=DEVICE)
    dva = make_router_data(cd["val"]["Z"], cd["val"]["YH"], cd["val"]["Y"], sc, device=DEVICE)
    policy, _ = _train("exact", dtr, dva, TINY, seed)
    return cd, dtr, route_eval(policy, dtr)


_CACHE = {}


def _pipeline_cached():
    if "p" not in _CACHE:
        _CACHE["p"] = _tiny_pipeline(0)
    return _CACHE["p"]


# ---------------------------------------------------------------- tests

def test_T1_path_probs_sum_to_one():
    Y, YH, C = _planted(64, 0, "feature")
    d = _toy(Y, YH, C)
    seed_everything(0)
    policy = SwitchPolicy(4).to(DEVICE)
    with torch.no_grad():
        policy.net[-1].bias.fill_(1.3)  # move p away from 0.5
    idx = torch.arange(64, device=DEVICE)
    for order in (None, make_orders(64, True, torch.Generator().manual_seed(0), DEVICE)):
        paths = enumerate_paths(policy, d, idx, order)
        _, tot = exact_J(policy, d, idx, order, paths)
        assert (tot - 1).abs().max() < 1e-5, tot
        assert (p_win_from_paths(paths, 64).sum(1) - 1).abs().max() < 1e-5


def test_T2_equal_heads_zero_gradient():
    rng = np.random.default_rng(0)
    Y = rng.uniform(200, 290, 64)
    col = Y + rng.normal(0, 10, 64)
    d = _toy(Y, np.stack([col] * 3, 1), rng.normal(size=(64, 4)), dtype=torch.float64)
    seed_everything(0)
    policy = SwitchPolicy(4).double().to(DEVICE)
    idx = torch.arange(64, device=DEVICE)
    g = torch.autograd.grad(exact_loss(policy, d, idx), list(policy.parameters()), allow_unused=True)
    gn = torch.sqrt(sum((x ** 2).sum() for x in g if x is not None))
    assert gn < 1e-8, f"exact grad norm {gn}"
    _, s = rloo_loss(policy, d, idx, 8, 0.0, None, torch.Generator().manual_seed(0))
    assert s["adv"].abs().max() < 1e-9, f"RLOO advantage {s['adv'].abs().max()}"


def test_T3_planted_winner():
    Y, YH, C = _planted(400, 1, "head2")
    Yv, YHv, Cv = _planted(200, 2, "head2")
    sc = Scaler(C, YH)
    dtr, dva = make_router_data(C, YH, Y, sc, device=DEVICE), make_router_data(Cv, YHv, Yv, sc, device=DEVICE)
    cfg = replace(TINY, router_epochs=60, router_patience=60)
    for mode in ("exact", "rloo", "rloo_explore", "exact_entropy"):
        policy, _ = _train(mode, dtr, dva, cfg)
        frac = (route_eval(policy, dva)["head"] == 2).float().mean().item()
        assert frac > 0.95, f"{mode}: picks head 2 for only {frac:.2%}"


def test_T4_feature_dependent_winner():
    Y, YH, C = _planted(600, 3, "feature")
    Yv, YHv, Cv = _planted(300, 4, "feature")
    sc = Scaler(C, YH)
    dtr, dva = make_router_data(C, YH, Y, sc, device=DEVICE), make_router_data(Cv, YHv, Yv, sc, device=DEVICE)
    cfg = replace(TINY, router_epochs=80, router_patience=80)
    best_single = dva.err.mean(0).min().item()
    for mode in ("exact", "rloo"):
        policy, _ = _train(mode, dtr, dva, cfg)
        mae = greedy_mae(route_eval(policy, dva), dva)
        assert mae < best_single, f"{mode}: router {mae:.2f} vs best single head {best_single:.2f}"


def test_T5_gradient_check():
    Y, YH, C = _planted(400, 5, "feature")
    d = _toy(Y, YH, C)
    seed_everything(0)
    policy = SwitchPolicy(4).to(DEVICE)
    idx = torch.arange(32, device=DEVICE)
    r0 = grad_check(policy, d, idx, (8, 64, 512, 4096), 20, seed=0)
    assert r0["passed"], f"init: {r0}"
    policy, _ = train_router(policy, d, d, "exact", replace(TINY, router_epochs=5, router_patience=10 ** 9), 0)
    r1 = grad_check(policy, d, idx, (8, 64, 512, 4096), 20, seed=1)
    assert r1["passed"], f"trained: {r1}"


def test_T6_head0_frozen():
    s = make_synthetic(n=300, seed=2)
    base, loss_fn, _ = train_stage_a(s["X_train"], s["y_train"], s["X_val"], s["y_val"], TINY, 0)
    snap = {k: v.clone() for k, v in base.state_dict().items()}
    train_stage_b(base, loss_fn, s["X_train"], s["y_train"], s["X_val"], s["y_val"], TINY, 0)
    for k, v in base.state_dict().items():
        assert torch.equal(v, snap[k]), f"{k} changed during Stage B"
    assert not any(p.requires_grad for p in base.parameters())


def test_T7_wta_splits_two_clusters():
    rng = np.random.default_rng(0)
    y = np.concatenate([230 + rng.normal(0, 3, 150), 285 + rng.normal(0, 3, 150)]).astype(np.float32)
    X = np.ones((300, 1), np.float32)  # no information in x: Z is constant, heads can only split by y
    base = BaseModel(1, [], 0.0, 1.0, float(y.mean()), float(y.std()))
    with torch.no_grad():
        base.head0.weight.zero_()
        base.head0.bias.zero_()      # head 0 predicts the overall mean
    freeze(base.to(DEVICE))
    cfg = replace(TINY, heads_epochs=100, heads_patience=100, heads_lr=1e-2)
    heads, _ = train_stage_b(base, CBAsymLoss(y), X, y, X, y, cfg, 0)
    with torch.no_grad():
        z = base.embed(torch.as_tensor(X, device=DEVICE))
        yh = torch.stack([base.to_days(h(z)) for h in heads], 1).cpu().numpy()
    a = 1 + np.abs(yh - y[:, None]).argmin(1)
    lo, hi = a[:150], a[150:]
    m_lo, m_hi = np.bincount(lo).argmax(), np.bincount(hi).argmax()
    assert m_lo != m_hi, "both clusters went to the same head"
    assert (lo == m_lo).mean() > 0.9 and (hi == m_hi).mean() > 0.9


def test_T8_bounds():
    _, dtr, ev = _pipeline_cached()
    err = dtr.err
    oracle = err.min(1).values.mean().item()
    router = greedy_mae(ev, dtr)
    worst = err.mean(0).max().item()
    assert oracle <= router + 1e-6 <= worst + 2e-6, (oracle, router, worst)


def test_T9_determinism():
    cd1, _, ev1 = _pipeline_cached()
    cd2, _, ev2 = _tiny_pipeline(0)
    for s in ("train", "val", "test"):
        assert np.array_equal(cd1[s]["YH"], cd2[s]["YH"]), f"{s} YHAT differs"
    assert torch.equal(ev1["P_win"], ev2["P_win"])


def test_T10_batch_extremes():
    Y, YH, C = _planted(20, 6, "feature")
    d = _toy(Y, YH, C)
    for bs in (1, len(d)):
        for mode in ("rloo", "exact", "supervised", "rloo_explore", "exact_entropy"):
            _train(mode, d, d, replace(TINY, router_bs=bs, router_epochs=2, router_patience=5))


# ---------------------------------------------------------------- exploration (S1-S5)

def _rloo_loss_reference(policy, data, idx, M, beta, gen):
    """Frozen copy of the pre-exploration on-policy rloo_loss (default order), for S2."""
    B = idx.numel()
    i = idx.repeat_interleave(M)
    n = i.numel()
    dev = data.Y.device
    order = make_orders(n, device=dev)
    champ = order[:, 0].clone()
    logp, ent = data.Y.new_zeros(n), data.Y.new_zeros(n)
    C, YHs = data.C[i], data.YHs[i]
    prev = torch.zeros_like(champ)
    for t in range(1, T + 1):
        chal = order[:, t]
        logit = policy(C, champ, chal, YHs, t, prev)
        p = torch.sigmoid(logit)
        a = (torch.rand(n, generator=gen).to(device=dev, dtype=p.dtype) < p.detach()).to(p.dtype)
        lp1, lp0 = F.logsigmoid(logit), F.logsigmoid(-logit)
        logp = logp + a * lp1 + (1 - a) * lp0
        ent = ent - (p * lp1 + (1 - p) * lp0)
        champ = torch.where(a.bool(), chal, champ)
        prev = 1 + a.long()
    R = data.R[i, champ].view(B, M)
    logp, ent = logp.view(B, M), ent.view(B, M)
    b = (R.sum(1, keepdim=True) - R) / (M - 1)
    return -((R - b).detach() * logp).mean() - beta * ent.mean()


def test_S1_uniform_exploration():
    Y, YH, C = _planted(300, 7, "feature")
    d = _toy(Y, YH, C)
    seed_everything(0)
    policy = SwitchPolicy(4).to(DEVICE)
    with torch.no_grad():
        policy.net[-1].bias.fill_(3.0)  # p_theta far from uniform, so eps = 1 must ignore it
    _, _, _, _, champ = rollout(policy, d, torch.arange(300, device=DEVICE), 100,
                                gen=torch.Generator().manual_seed(0), eps=1.0)
    frac = np.bincount(champ.reshape(-1).cpu().numpy(), minlength=3) / champ.numel()
    assert np.all(np.abs(frac - 1 / 3) < 0.02), frac


def test_S2_eps0_is_on_policy():
    Y, YH, C = _planted(64, 8, "feature")
    d = _toy(Y, YH, C)
    seed_everything(0)
    policy = SwitchPolicy(4).to(DEVICE)
    idx = torch.arange(64, device=DEVICE)
    new, s = rloo_loss(policy, d, idx, 8, 0.01, None, torch.Generator().manual_seed(3), eps=0.0, adv_norm=False)
    ref = _rloo_loss_reference(policy, d, idx, 8, 0.01, torch.Generator().manual_seed(3))
    assert torch.all(s["rho"] == 1), "rho != 1 at eps = 0"
    assert torch.equal(new, ref), f"{new.item()} vs reference {ref.item()}"


def test_S3_is_gradient_check():
    Y, YH, C = _planted(400, 9, "feature")
    d = _toy(Y, YH, C)
    seed_everything(0)
    policy = SwitchPolicy(4).to(DEVICE)
    idx = torch.arange(32, device=DEVICE)
    for eps in (0.5, 1.0):
        r = grad_check(policy, d, idx, (4096,), 20, seed=0, eps=eps)
        assert r["rows"][-1]["cos"] > 0.99, f"eps={eps}: {r['rows']}"


def test_S4_schedule_values():
    cfg = replace(TINY, router_epochs=100, eps_start=1.0, eps_end=0.0, explore_frac=0.3, eps_hold=0.1)
    E = cfg.router_epochs
    want = {0: (1.0, 1.0), 9: (1.0, 1 - 9 / 30), 10: (1.0, 1 - 10 / 30), 20: (0.5, 1 - 20 / 30),
            30: (0.0, 0.0), 99: (0.0, 0.0)}
    for ep, (e, b) in want.items():
        got = explore_schedule(ep, E, cfg)
        assert abs(got[0] - e) < 1e-9 and abs(got[1] - b) < 1e-9, f"epoch {ep}: got {got}, want {(e, b)}"


def test_S5_no_early_stop_in_exploration():
    Y, YH, C = _planted(64, 10, "feature")
    d = _toy(Y, YH, C)
    cfg = replace(TINY, router_epochs=40, router_patience=1, explore_frac=0.5, eps_hold=0.1)
    for mode in ("rloo_explore", "exact_entropy"):
        _, hist = _train(mode, d, d, cfg)
        assert len(hist) > 20, f"{mode} stopped at epoch {len(hist)}, inside the exploration window (20)"
        assert not any(h["selecting"] for h in hist[:20]) and all(h["selecting"] for h in hist[20:])


def test_S6_router_state_inputs():
    """router_state "t_prev": the logit depends on t and a_{t-1}; "none" ignores both; rollout / exact / greedy
    still agree (path probs sum to 1, exact gradient matches RLOO) with the extra inputs."""
    Y, YH, C = _planted(64, 11, "feature")
    d = _toy(Y, YH, C)
    n = len(d)
    champ, chal = torch.zeros(n, dtype=torch.long, device=DEVICE), torch.full((n,), 2, dtype=torch.long, device=DEVICE)
    none, stay, switch = (torch.full_like(champ, v) for v in (0, 1, 2))
    seed_everything(0)
    pol = SwitchPolicy(4, n_steps=T, state="t_prev").to(DEVICE)
    with torch.no_grad():
        base = pol(d.C, champ, chal, d.YHs, 1, none)
        assert not torch.allclose(base, pol(d.C, champ, chal, d.YHs, 2, none)), "t ignored"
        assert not torch.allclose(pol(d.C, champ, chal, d.YHs, 2, stay), pol(d.C, champ, chal, d.YHs, 2, switch)), \
            "a_{t-1} ignored"
    seed_everything(0)
    pol0 = SwitchPolicy(4, n_steps=T, state="none").to(DEVICE)
    with torch.no_grad():
        assert torch.equal(pol0(d.C, champ, chal, d.YHs, 1, none), pol0(d.C, champ, chal, d.YHs, 2, switch))
    idx = torch.arange(n, device=DEVICE)
    order = make_orders(n, True, torch.Generator().manual_seed(0), DEVICE)
    _, tot = exact_J(pol, d, idx, order)
    assert (tot - 1).abs().max() < 1e-5, tot
    r = grad_check(pol, d, idx[:32], (4096,), 20, seed=0)
    assert r["rows"][-1]["cos"] > 0.99, r["rows"]
    # state_fill ablations: same parameters, state block replaced by zeros (t / a_{t-1} ignored) or fresh noise
    seed_everything(0)
    polz = SwitchPolicy(4, n_steps=T, state="t_prev", state_fill="zeros").to(DEVICE)
    polz.load_state_dict(pol.state_dict())
    with torch.no_grad():
        assert torch.equal(polz(d.C, champ, chal, d.YHs, 1, none), polz(d.C, champ, chal, d.YHs, 2, switch))
    polr = SwitchPolicy(4, n_steps=T, state="t_prev", state_fill="random").to(DEVICE)
    polr.load_state_dict(pol.state_dict())
    with torch.no_grad():
        assert not torch.equal(polr(d.C, champ, chal, d.YHs, 1, none), polr(d.C, champ, chal, d.YHs, 1, none))


def _fake_run(run_dir):
    rng = np.random.default_rng(0)
    frames = []
    for split, n in (("train", 120), ("val", 40), ("test", 60)):
        Y = rng.uniform(200, 290, n)
        YH = Y[:, None] + rng.normal(0, 10, (n, 3))
        err = np.abs(YH - Y[:, None])
        head = rng.integers(0, 3, n)
        P = rng.dirichlet(np.ones(3), n)
        df = pd.DataFrame({"i": np.arange(n), "split": split, "fold_id": rng.integers(0, 5, n) if split == "train" else -1,
                           "Y": Y, **{f"yhat_{k}": YH[:, k] for k in range(3)},
                           "wta_assign": rng.integers(0, 3, n) if split == "train" else -1,
                           "oracle_head": err.argmin(1), "router_head": head,
                           **{f"P_win_{k}": P[:, k] for k in range(3)},
                           "p_match1": rng.uniform(0, 1, n), "p_match2": rng.uniform(0, 1, n),
                           "router_err": err[np.arange(n), head], "oracle_err": err.min(1), "base_err": err[:, 0],
                           **{f"z_{j}": rng.normal(size=n) for j in range(4)}})
        frames.append(df)
    pd.concat(frames).to_csv(run_dir / "per_sample_rloo_seed0.csv", index=False)
    def hist(L, explore=False):
        out = []
        for e in range(L):
            eps = max(0.0, 1 - e / 9) if explore else 0.0
            out.append({"epoch": e + 1, "eps": eps, "beta": eps, "selecting": e >= 9 or not explore,
                        "hold_end": 3.0 if explore else 0.0, "explore_end": 9.0 if explore else 0.0,
                        "train_exp_mae": 10 - e / 10, "val_greedy_mae": 11 - e / 12, "val_exp_mae": 11 - e / 11,
                        "val_path_entropy": 1.3 - e / 30, "train_rollout_entropy": 1.2 - e / 30,
                        "val_frac_0": .3, "val_frac_1": .3, "val_frac_2": .4,
                        "beh_frac_0": 1 / 3 + 0.2 * (1 - eps) if explore else None,
                        "beh_frac_1": 1 / 3 if explore else None, "beh_frac_2": 1 / 3 - 0.2 * (1 - eps) if explore else None,
                        "rho_mean": 1.0 + 0.1 * eps if explore else None, "rho_max": 3.0 if explore else None,
                        "ess_frac": 0.9 if explore else None})
        return out

    gc_rows = [{"M": M, "cos": 1 - 1 / M, "rel_err": 1 / np.sqrt(M), "single_cos": 0.5} for M in (8, 64, 512, 4096)]
    logs = {"router": {"rloo": {"0": hist(30), "1": hist(25)}, "exact": {"0": hist(20), "1": hist(28)},
                       "rloo_explore": {"0": hist(30, True), "1": hist(26, True)},
                       "exact_entropy": {"0": hist(30, True)}},
            "stageB": {"0": [[0.5, 0.3, 0.2]] * 10, "1": [[0.4, 0.4, 0.2]] * 12},
            "gradcheck": {"0": {"init": {"rows": gc_rows, "slope": -0.5, "passed": True},
                                "trained": {"rows": gc_rows, "slope": -0.5, "passed": True}}}}
    (run_dir / "logs.json").write_text(json.dumps(logs))
    rows = [{"seed": s, "method": m, "split": sp, "mae_all": rng.uniform(5, 15), "mae_pre": rng.uniform(5, 25),
             "mae_term": rng.uniform(5, 15)}
            for s in (0, 1) for m in plots.METHOD_ORDER for sp in ("train", "val", "test")]
    pd.DataFrame(rows).to_csv(run_dir / "summary.csv", index=False)


def test_T11_plots():
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        _fake_run(run_dir)
        plots.make_all(run_dir, run_dir / "plots", mode="rloo", seed=0)
        missing = [f"{n}.{ext}" for n in plots.expected_names() for ext in ("png", "pdf")
                   if not (run_dir / "plots" / f"{n}.{ext}").exists()]
        assert not missing, f"missing plot files: {missing}"


TESTS = [test_T1_path_probs_sum_to_one, test_T2_equal_heads_zero_gradient, test_T3_planted_winner,
         test_T4_feature_dependent_winner, test_T5_gradient_check, test_T6_head0_frozen,
         test_T7_wta_splits_two_clusters, test_T8_bounds, test_T9_determinism, test_T10_batch_extremes,
         test_T11_plots, test_S1_uniform_exploration, test_S2_eps0_is_on_policy, test_S3_is_gradient_check,
         test_S4_schedule_values, test_S5_no_early_stop_in_exploration, test_S6_router_state_inputs]


def main():
    global TINY, DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    DEVICE = resolve_device(ap.parse_args().device)
    TINY = replace(TINY, device=DEVICE)
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(DEVICE)})" if DEVICE.startswith("cuda") else ""))
    # warn_only: a CUDA op without a deterministic kernel warns (and T9 would then show it) instead of crashing
    torch.use_deterministic_algorithms(True, warn_only=True)
    failed = []
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception:
            failed.append(t.__name__)
            print(f"FAIL  {t.__name__}", flush=True)
            traceback.print_exc()
    print(f"\n{len(TESTS) - len(failed)}/{len(TESTS)} passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
