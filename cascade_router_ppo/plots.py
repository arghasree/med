"""cascade_router plots (P1-P14) with the "ppo" mode registered, plus P15 PPO diagnostics.

    python -m cascade_router_ppo.plots --run_dir runs/<run> --plot_dir plots/<run> [--mode ppo --seed 0]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_router import plots as base_plots
from cascade_router.plots import _nanstat, _save, _seed_matrix, plt

PPO_COLOR = "#17becf"
base_plots.MODE_COLORS["ppo"] = PPO_COLOR
base_plots.METHOD_COLORS["ppo"] = PPO_COLOR
base_plots.METHOD_LABELS["ppo"] = "PPO actor-critic router"
if "ppo" not in base_plots.METHOD_ORDER:
    base_plots.METHOD_ORDER = base_plots.METHOD_ORDER + ("ppo",)

PPO_KEYS = (("pg_loss", "policy (clipped surrogate) loss"), ("v_loss", "value loss (scaled reward units)"),
            ("explained_var", "critic explained variance"), ("approx_kl", "approx KL(pi_old || pi)"),
            ("clip_frac", "clip fraction"), ("train_rollout_entropy", "rollout entropy (nats, summed over steps)"))


def plot_ppo_diagnostics(logs, out_dir, mode="ppo"):
    runs = [r for r in (logs.get("router", {}).get(mode) or {}).values() if r]
    if not runs:
        return []
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, (key, title) in zip(axes.ravel(), PPO_KEYS):
        A = _seed_matrix(runs, key)
        mu, sd = _nanstat(A, np.nanmean), _nanstat(A, np.nanstd)
        x = np.arange(1, len(mu) + 1)
        ax.plot(x, mu, color=PPO_COLOR)
        ax.fill_between(x, mu - sd, mu + sd, color=PPO_COLOR, alpha=0.2, linewidth=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
    fig.suptitle(f"PPO diagnostics -- {mode} (mean +/- sd over {len(runs)} seeds)")
    return _save(fig, out_dir, "P15_ppo_diagnostics")


def make_all(run_dir, plot_dir, mode="ppo", seed=0):
    written = base_plots.make_all(run_dir, plot_dir, mode=mode, seed=seed)
    logs_p = Path(run_dir) / "logs.json"
    logs = json.loads(logs_p.read_text()) if logs_p.exists() else {}
    if mode == "ppo":
        written += base_plots.plot_choice_vs_epoch(logs, plot_dir, mode="ppo")
    written += plot_ppo_diagnostics(logs, plot_dir)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--plot_dir", required=True)
    ap.add_argument("--mode", default="ppo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(f"wrote {len(make_all(a.run_dir, a.plot_dir, a.mode, a.seed))} files to {a.plot_dir}")
