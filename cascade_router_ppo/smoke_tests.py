"""Smoke tests for the PPO actor-critic router. Run inside a job, not on a login node:

    python -m cascade_router_ppo.smoke_tests [--device auto|cpu|cuda]
"""
import argparse
import sys
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from cascade_router.config import resolve_device
from cascade_router.router import (Scaler, T, enumerate_paths, exact_J, greedy_mae, make_orders, make_router_data,
                                   p_win_from_paths, route_eval)
from cascade_router.smoke_tests import _planted
from cascade_router.utils import seed_everything

from .config import PPOCfg, parse_args
from .models import ActorCritic
from .ppo import ppo_rollout, train_ppo

TINY = PPOCfg(seeds=[0], verbose=False, base_epochs=15, base_patience=5, heads_epochs=15, heads_patience=5,
              router_epochs=20, router_patience=10, router_lr=3e-3)
DEVICE = TINY.device


def _data(n, seed, kind):
    Y, YH, C = _planted(n, seed, kind)
    Yv, YHv, Cv = _planted(n // 2, seed + 100, kind)
    sc = Scaler(C, YH)
    return make_router_data(C, YH, Y, sc, device=DEVICE), make_router_data(Cv, YHv, Yv, sc, device=DEVICE)


def _policy(d, cfg, seed=0):
    seed_everything(seed)
    return ActorCritic(d.C.shape[1], emb_dim=cfg.emb_dim, width=cfg.ac_width, depth=cfg.ac_depth, n_steps=T,
                       state=cfg.router_state).to(DEVICE)


def test_P1_shapes_and_shared_trunk():
    dtr, _ = _data(64, 0, "feature")
    for depth, width in ((1, 8), (2, 64), (4, 32)):
        pol = _policy(dtr, replace(TINY, ac_depth=depth, ac_width=width))
        n_lin = sum(isinstance(m, torch.nn.Linear) for m in pol.trunk)
        assert n_lin == depth, (n_lin, depth)
        champ = torch.zeros(64, dtype=torch.long, device=DEVICE)
        chal = torch.ones_like(champ)
        logit, v = pol.forward_ac(dtr.C, champ, chal, dtr.YHs, 1, torch.zeros_like(champ))
        assert logit.shape == v.shape == (64,)
        assert torch.equal(pol(dtr.C, champ, chal, dtr.YHs, 1, torch.zeros_like(champ)), logit)
        # actor and critic losses both reach the shared trunk; each head only gets its own loss
        pol.critic.weight.data.normal_()
        pol.zero_grad()
        _, v = pol.forward_ac(dtr.C, champ, chal, dtr.YHs, 1, torch.zeros_like(champ))
        v.sum().backward()
        assert pol.trunk[0].weight.grad.abs().sum() > 0 and pol.actor.weight.grad is None
        assert next(pol.parameters()).device.type == torch.device(DEVICE).type
    try:
        ActorCritic(4, depth=0)
        raise AssertionError("depth 0 accepted")
    except ValueError:
        pass


def test_P2_path_probs_sum_to_one():
    dtr, _ = _data(64, 1, "feature")
    pol = _policy(dtr, TINY)
    with torch.no_grad():
        pol.actor.bias.fill_(1.3)
    idx = torch.arange(64, device=DEVICE)
    paths = enumerate_paths(pol, dtr, idx)
    _, tot = exact_J(pol, dtr, idx, None, paths)
    assert (tot - 1).abs().max() < 1e-5
    assert (p_win_from_paths(paths, 64).sum(1) - 1).abs().max() < 1e-5


def test_P3_gae_by_hand():
    """2-step episode, gamma=1: A_2 = R - V_2, A_1 = (V_2 - V_1) + lambda * A_2; returns = A + V."""
    dtr, _ = _data(16, 2, "feature")
    pol = _policy(dtr, TINY)
    with torch.no_grad():
        pol.critic.weight.normal_(0, 0.5)
        pol.critic.bias.fill_(0.3)
    idx = torch.arange(16, device=DEVICE)
    order = make_orders(16 * 4, device=DEVICE)
    lam, rs = 0.7, 3.0
    S = ppo_rollout(pol, dtr, idx, 4, order, torch.Generator().manual_seed(0), rs, 1.0, lam)
    R = S["R"] / rs
    A2 = R - S["v"][1]
    A1 = S["v"][1] - S["v"][0] + lam * A2
    assert torch.allclose(S["adv"][1], A2, atol=1e-6) and torch.allclose(S["adv"][0], A1, atol=1e-6)
    assert torch.allclose(S["ret"], S["adv"] + S["v"], atol=1e-6)
    # with lambda = 1 the first-step return is the episode reward
    S1 = ppo_rollout(pol, dtr, idx, 4, order, torch.Generator().manual_seed(0), rs, 1.0, 1.0)
    assert torch.allclose(S1["ret"][0], S1["R"] / rs, atol=1e-5)


def test_P4_planted_winner():
    dtr, dva = _data(400, 3, "head2")
    cfg = replace(TINY, router_epochs=60, router_patience=60)
    pol, hist = train_ppo(_policy(dtr, cfg), dtr, dva, "ppo", cfg, 0)
    frac = (route_eval(pol, dva)["head"] == 2).float().mean().item()
    assert frac > 0.95, f"ppo picks head 2 for only {frac:.2%}"
    for k in ("pg_loss", "v_loss", "approx_kl", "clip_frac", "explained_var"):
        assert k in hist[-1], k


def test_P5_feature_dependent_winner():
    dtr, dva = _data(600, 4, "feature")
    cfg = replace(TINY, router_epochs=80, router_patience=80)
    best_single = dva.err.mean(0).min().item()
    for depth, width in ((1, 64), (3, 32)):
        c = replace(cfg, ac_depth=depth, ac_width=width)
        pol, _ = train_ppo(_policy(dtr, c), dtr, dva, "ppo", c, 0)
        mae = greedy_mae(route_eval(pol, dva), dva)
        assert mae < best_single, f"ppo {depth}x{width}: router {mae:.2f} vs best single head {best_single:.2f}"


def test_P6_other_modes_and_batch_extremes():
    dtr, _ = _data(20, 5, "feature")
    for bs in (1, len(dtr)):
        for mode in ("ppo", "rloo", "exact"):
            c = replace(TINY, router_bs=bs, router_epochs=2, router_patience=5, ppo_minibatches=4, target_kl=0.01,
                        vf_clip=0.2)
            train_ppo(_policy(dtr, c), dtr, dtr, mode, c, 0)


def test_P7_determinism():
    dtr, dva = _data(200, 6, "feature")
    cfg = replace(TINY, router_epochs=5, router_patience=10)
    p1, _ = train_ppo(_policy(dtr, cfg), dtr, dva, "ppo", cfg, 0)
    p2, _ = train_ppo(_policy(dtr, cfg), dtr, dva, "ppo", cfg, 0)
    assert torch.equal(route_eval(p1, dva)["P_win"], route_eval(p2, dva)["P_win"])


def test_P8_end_to_end_run():
    """Full pipeline (Stage A/B + PPO router + plots) on tiny synthetic data, through the CLI parser."""
    from . import run
    with tempfile.TemporaryDirectory() as tmp:
        argv = ["--data", "synthetic", "--run_name", "e2e", "--out_root", f"{tmp}/runs", "--plot_root",
                f"{tmp}/plots", "--device", DEVICE, "--seeds", "0", "--verbose", "false", "--k_folds", "2",
                "--base_epochs", "10", "--heads_epochs", "10", "--router_epochs", "4", "--ac_depth", "3",
                "--ac_width", "16", "--modes", "ppo", "rloo"]
        assert parse_args(argv).ac_depth == 3
        run.main(argv)
        rd = Path(tmp) / "runs" / "e2e"
        for f in ("summary_agg.csv", "logs.json", "per_sample_ppo_seed0.csv", "router_ppo_seed0.pt"):
            assert (rd / f).exists(), f
        pd_dir = Path(tmp) / "plots" / "e2e"
        for n in ("P1_learning_curves", "P8_summary_test", "P12_choice_vs_epoch", "P15_ppo_diagnostics"):
            assert (pd_dir / f"{n}.png").exists(), n


TESTS = [test_P1_shapes_and_shared_trunk, test_P2_path_probs_sum_to_one, test_P3_gae_by_hand,
         test_P4_planted_winner, test_P5_feature_dependent_winner, test_P6_other_modes_and_batch_extremes,
         test_P7_determinism, test_P8_end_to_end_run]


def main():
    global TINY, DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    DEVICE = resolve_device(ap.parse_args().device)
    TINY = replace(TINY, device=DEVICE)
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(DEVICE)})" if DEVICE.startswith("cuda") else ""))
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
