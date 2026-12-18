"""PPO actor-critic router vs RLOO router (or any set of router runs). Reads only files the runs wrote; no training.

    python -m cascade_router_ppo.compare_rloo \
        --runs rloo=runs/real_v2:rloo ppo=runs/ppo_real_v2:ppo \
        --plot_dir plots/ppo_vs_rloo_v2

Each entry is label=<run_dir>:<mode>. The first entry is the reference for the paired comparisons. Runs must share
seeds and data, so Stage A/B (hence the heads) are identical and every difference comes from the router; this is
checked (yhat columns must match per seed) before anything is plotted. More entries (e.g. the depth x width sweep
runs) can be added: ppo_d1_w16=runs/ppo_arch_d1_w16:ppo ...

Writes to plot_dir:
  C1_mae_<split>             greedy MAE (all / preterm / term): fixed heads, oracle, each router; seeds as dots
  C2_paired_diff_<split>     router minus reference, per seed (dots) and per sample (mean over seeds, 95% bootstrap CI)
  C3_learning_curves         val greedy MAE, val expected MAE, val path entropy vs epoch (mean +/- sd over seeds)
  C4_head_choice_<split>     share of samples routed to each head, per router and for the oracle
  compare_mae_<split>.csv    numbers behind C1
  compare_paired_<split>.csv numbers behind C2: mean diff + CI, per-seed diffs, Wilcoxon p on per-sample errors
                             (averaged over seeds), share of samples routed to the same head as the reference
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from cascade_router.plots import HEAD_COLORS, HEAD_LABELS, TAU, _save  # noqa: E402

ROUTER_COLORS = ("#2ca02c", "#17becf", "#e377c2", "#9467bd", "#8c564b", "#bcbd22", "#d62728", "#1f77b4")
FIXED_COLORS = {"base": HEAD_COLORS[0], "head1": HEAD_COLORS[1], "head2": HEAD_COLORS[2], "oracle": "#222222"}
FIXED_LABELS = {"base": "base (head 0)", "head1": "head 1", "head2": "head 2", "oracle": "oracle"}
METRICS = (("mae_all", "all"), ("mae_pre", "preterm (y < tau)"), ("mae_term", "term (y >= tau)"))


def parse_runs(items):
    runs = {}
    for it in items:
        label, rest = it.split("=", 1)
        d, mode = rest.rsplit(":", 1)
        runs[label] = {"dir": Path(d), "mode": mode}
    return runs


def load(runs):
    for label, r in runs.items():
        s = pd.read_csv(r["dir"] / "summary.csv")
        r["seeds"] = sorted(s.loc[s["method"] == r["mode"], "seed"].unique().tolist())
        if not r["seeds"]:
            raise ValueError(f"{label}: no rows for mode {r['mode']!r} in {r['dir']}/summary.csv")
        r["summary"] = s
        r["ps"] = {sd: pd.read_csv(r["dir"] / f"per_sample_{r['mode']}_seed{sd}.csv") for sd in r["seeds"]}
        logs = json.loads((r["dir"] / "logs.json").read_text())
        r["hist"] = [h for h in logs["router"][r["mode"]].values() if h]
    seeds = sorted(set.intersection(*(set(r["seeds"]) for r in runs.values())))
    if not seeds:
        raise ValueError("runs share no seeds")
    ref = next(iter(runs.values()))
    cols = [f"yhat_{k}" for k in range(3)] + ["Y"]
    for label, r in runs.items():
        for sd in seeds:
            a, b = ref["ps"][sd], r["ps"][sd]
            if len(a) != len(b) or not np.allclose(a[cols].to_numpy(), b[cols].to_numpy(), atol=1e-3):
                raise ValueError(f"{label} seed {sd}: head predictions differ from the reference run -- "
                                 "Stage A/B are not identical, a router comparison would be confounded")
    return seeds


def plot_mae(runs, seeds, split, out):
    ref = next(iter(runs.values()))["summary"]
    groups = [(m, FIXED_LABELS[m], FIXED_COLORS[m], ref[ref["method"] == m]) for m in FIXED_LABELS]
    for j, (label, r) in enumerate(runs.items()):
        s = r["summary"]
        groups.append((label, f"{label} ({r['mode']})", ROUTER_COLORS[j % len(ROUTER_COLORS)],
                       s[s["method"] == r["mode"]]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    rows = []
    w = 0.8 / len(groups)
    for ax, (met, title) in zip(axes, METRICS):
        for g, (key, lab, c, df) in enumerate(groups):
            v = df[(df["split"] == split) & (df["seed"].isin(seeds))].sort_values("seed")[met].to_numpy()
            ax.bar(g, v.mean(), 0.7, yerr=v.std(), capsize=3, color=c, alpha=0.85, label=lab)
            ax.scatter(np.full(len(v), g) + np.linspace(-0.15, 0.15, len(v)), v, s=10, color="k", zorder=3)
            rows.append({"split": split, "method": key, "metric": met, "mean": v.mean(), "sd": v.std(),
                         "n_seeds": len(v)})
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], rotation=30, ha="right")
        ax.set_title(title)
    axes[0].set_ylabel("greedy MAE (days)")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"Router comparison -- {split} MAE (mean +/- sd over {len(seeds)} seeds, dots = seeds)")
    _save(fig, out, f"C1_mae_{split}")
    return rows


def _boot_ci(x, rng, n=2000):
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def plot_paired(runs, seeds, split, out):
    labels = list(runs)
    ref_l, others = labels[0], labels[1:]
    if not others:
        return []
    rng = np.random.default_rng(0)

    def err(label, sd):
        d = runs[label]["ps"][sd]
        return d[d["split"] == split]

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for j, lab in enumerate(others, start=1):
        c = ROUTER_COLORS[j % len(ROUTER_COLORS)]
        E = np.stack([err(lab, sd)["router_err"].to_numpy() - err(ref_l, sd)["router_err"].to_numpy()
                      for sd in seeds])  # [seeds, N]
        y = err(ref_l, seeds[0])["Y"].to_numpy()
        per_sample = E.mean(0)
        for ax, (name, mask) in zip(axes, (("all", np.ones_like(y, bool)), ("preterm", y < TAU),
                                            ("term", y >= TAU))):
            if not mask.any():
                continue
            per_seed = E[:, mask].mean(1)
            ps = per_sample[mask]
            lo, hi = _boot_ci(ps, rng)
            ax.errorbar(j, ps.mean(), yerr=[[ps.mean() - lo], [hi - ps.mean()]], fmt="o", color=c, capsize=4,
                        ms=7, label=f"{lab} - {ref_l}")
            ax.scatter(np.full(len(per_seed), j + 0.15), per_seed, s=14, color=c, marker="x")
            try:
                p = wilcoxon(ps).pvalue if np.any(ps != 0) else 1.0
            except ValueError:
                p = float("nan")
            rows.append({"split": split, "router": lab, "reference": ref_l, "subset": name,
                         "mean_diff_days": ps.mean(), "ci_lo": lo, "ci_hi": hi,
                         "per_seed_diff": per_seed.round(3).tolist(), "wilcoxon_p": p,
                         "frac_same_head": float(np.mean([(err(lab, sd)["router_head"].to_numpy()
                                                           == err(ref_l, sd)["router_head"].to_numpy())[mask].mean()
                                                          for sd in seeds]))})
            ax.set_title(f"{name}")
    for ax in axes:
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(1, len(others) + 1))
        ax.set_xticklabels(others, rotation=30, ha="right")
    axes[0].set_ylabel(f"router error minus {ref_l} (days)\n< 0: better than {ref_l}")
    fig.suptitle(f"Paired difference vs {ref_l} -- {split} (dot = per-sample mean over seeds, 95% bootstrap CI; "
                 "x = per seed)")
    _save(fig, out, f"C2_paired_diff_{split}")
    return rows


def plot_curves(runs, out):
    keys = (("val_greedy_mae", "val greedy MAE (days)"), ("val_exp_mae", "val expected MAE (days)"),
            ("val_path_entropy", "val path entropy (nats)"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for j, (lab, r) in enumerate(runs.items()):
        c = ROUTER_COLORS[j % len(ROUTER_COLORS)]
        L = max(len(h) for h in r["hist"])
        for ax, (k, title) in zip(axes, keys):
            A = np.full((len(r["hist"]), L), np.nan)
            for i, h in enumerate(r["hist"]):
                A[i, :len(h)] = [row.get(k, np.nan) for row in h]
            with np.errstate(all="ignore"):
                mu, sd = np.nanmean(A, 0), np.nanstd(A, 0)
            x = np.arange(1, L + 1)
            ax.plot(x, mu, color=c, label=f"{lab} ({len(r['hist'])} seeds)")
            ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.15, linewidth=0)
            ax.set_title(title)
            ax.set_xlabel("epoch")
    axes[2].axhline(np.log(4), color="grey", ls=":", lw=0.8)
    axes[0].legend(fontsize=8)
    fig.suptitle("Learning curves (mean +/- sd over seeds; runs end at early stopping)")
    _save(fig, out, "C3_learning_curves")


def plot_head_choice(runs, seeds, split, out):
    bars = []
    ref = next(iter(runs.values()))
    d0 = pd.concat([ref["ps"][sd][ref["ps"][sd]["split"] == split] for sd in seeds])
    bars.append(("oracle", np.bincount(d0["oracle_head"], minlength=3) / len(d0)))
    for lab, r in runs.items():
        d = pd.concat([r["ps"][sd][r["ps"][sd]["split"] == split] for sd in seeds])
        bars.append((lab, np.bincount(d["router_head"], minlength=3) / len(d)))
    fig, ax = plt.subplots(figsize=(1.6 * len(bars) + 2, 4))
    bottom = np.zeros(len(bars))
    for k in range(3):
        v = np.array([b[1][k] for b in bars])
        ax.bar(range(len(bars)), v, bottom=bottom, color=HEAD_COLORS[k], label=HEAD_LABELS[k], edgecolor="white")
        for i, (vi, bi) in enumerate(zip(v, bottom)):
            if vi > 0.04:
                ax.text(i, bi + vi / 2, f"{vi:.0%}", ha="center", va="center", fontsize=8, color="white")
        bottom += v
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of samples (pooled over seeds)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"Head choice -- {split}")
    _save(fig, out, f"C4_head_choice_{split}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="label=<run_dir>:<mode>; first is the reference")
    ap.add_argument("--plot_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    a = ap.parse_args(argv)
    runs = parse_runs(a.runs)
    seeds = load(runs)
    out = Path(a.plot_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"comparing {list(runs)} on seeds {seeds}")
    plot_curves(runs, out)
    for split in a.splits:
        mae = pd.DataFrame(plot_mae(runs, seeds, split, out))
        paired = pd.DataFrame(plot_paired(runs, seeds, split, out))
        plot_head_choice(runs, seeds, split, out)
        mae.to_csv(out / f"compare_mae_{split}.csv", index=False)
        paired.to_csv(out / f"compare_paired_{split}.csv", index=False)
        print(f"\n== {split} ==")
        print(mae.pivot(index="method", columns="metric", values="mean").round(2).to_string())
        if len(paired):
            print(paired[["router", "subset", "mean_diff_days", "ci_lo", "ci_hi", "wilcoxon_p",
                          "frac_same_head"]].round(4).to_string(index=False))
    print(f"\nwrote plots to {out}")


if __name__ == "__main__":
    main()
