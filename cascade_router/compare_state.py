"""Does the judge's state input (t, a_{t-1}) matter? Compares runs that differ only in --router_state_fill.

Reads only files the runs wrote (summary.csv, per_sample_<mode>_seed<s>.csv, logs.json); no retraining.

    python -m cascade_router.compare_state \
        --runs real=runs/real_v2 zeros=runs/ablation_real_v2_state_zeros random=runs/ablation_real_v2_state_random \
        --plot_dir plots/state_ablation_v2

The runs share seeds, so Stage A/B (and hence the heads) are identical and every difference comes from the router.
This is checked (yhat columns must match) before anything is plotted.

Writes to plot_dir:
  S1_mae_by_variant_<split>      greedy MAE (all / preterm / term) per router mode, seeds as dots, mean +/- sd
  S2_paired_diff_<split>         per-sample router error of variant minus real: mean over seeds, 95% bootstrap CI
  S3_learning_curves             val greedy MAE vs epoch per mode, mean +/- sd over seeds
  S4_routing_agreement_<split>   share of samples routed to the same head as real; grey = real vs real across seeds
  S5_head_choice_<split>         share of samples routed to each head
  state_ablation_<split>.csv     the numbers behind S1 / S2 / S4, incl. a Wilcoxon signed-rank p
"""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from .plots import HEAD_COLORS, HEAD_LABELS, METHOD_LABELS, _save  # noqa: E402

VARIANT_COLORS = {"real": "#2a78d6", "zeros": "#eb6834", "random": "#1baf7a"}
EXTRA_COLORS = ("#eda100", "#e87ba4", "#008300")
REF_COLOR = "#8a8a85"
METRICS = (("mae_all", "all"), ("mae_pre", "preterm (y < tau)"), ("mae_term", "term (y >= tau)"))


def load_run(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    logs = json.loads((path / "logs.json").read_text())
    summary = pd.read_csv(path / "summary.csv")
    per = {(m, s): pd.read_csv(path / f"per_sample_{m}_seed{s}.csv") for m in cfg["modes"] for s in cfg["seeds"]}
    return {"cfg": cfg, "logs": logs, "summary": summary, "per": per}


def check_same_heads(runs, ref):
    """Same seeds -> same cascade. If not, the comparison is confounded by different heads."""
    worst = 0.0
    for name, r in runs.items():
        for key, df in r["per"].items():
            d0 = runs[ref]["per"][key]
            cols = [f"yhat_{k}" for k in range(3)]
            if len(df) != len(d0) or not (df["split"].values == d0["split"].values).all():
                raise SystemExit(f"{name} {key}: sample rows differ from {ref}")
            worst = max(worst, float(np.abs(df[cols].values - d0[cols].values).max()))
    print(f"max |yhat difference| across runs: {worst:.2e} days" +
          ("" if worst < 1e-3 else "  <-- heads differ, so differences are NOT only due to the router state"))
    return worst


def color_of(variants):
    extra = iter(EXTRA_COLORS)
    return {v: VARIANT_COLORS.get(v) or next(extra) for v in variants}


def _style(ax):
    ax.grid(axis="y", color="#e5e5e2", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _mode_ticks(ax, modes):
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels([METHOD_LABELS.get(m, m).replace(" router", "") for m in modes], rotation=20, ha="right")


# ---------------------------------------------------------------- S1

def plot_mae(runs, modes, split, colors, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    names = list(runs)
    w = 0.8 / len(names)
    ref = runs[names[0]]["summary"]
    ref = ref[ref["split"] == split]
    for ax, (col, title) in zip(axes, METRICS):
        for j, (name, r) in enumerate(runs.items()):
            s = r["summary"]
            s = s[(s["split"] == split)]
            for i, m in enumerate(modes):
                v = s.loc[s["method"] == m, col].values
                x = i + (j - (len(names) - 1) / 2) * w
                ax.scatter(np.full(len(v), x), v, s=14, color=colors[name], alpha=0.45, linewidths=0, zorder=2)
                ax.errorbar(x, v.mean(), yerr=v.std(), fmt="o", ms=7, color=colors[name], mec="white", mew=1.5,
                            capsize=3, lw=1.5, zorder=3, label=name if i == 0 else None)
        for meth, ls in (("base", "--"), ("oracle", ":")):
            v = ref.loc[ref["method"] == meth, col]
            if len(v):
                ax.axhline(v.mean(), color=REF_COLOR, ls=ls, lw=1, zorder=1)
                ax.annotate(meth, (len(modes) - 0.5, v.mean()), color=REF_COLOR, fontsize=8, va="bottom", ha="right")
        _mode_ticks(ax, modes)
        ax.set_title(f"{title}")
        _style(ax)
    axes[0].set_ylabel(f"{split} greedy MAE (days)")
    axes[0].legend(title="state input", frameon=False)
    fig.suptitle(f"Router MAE by state input ({split}; dots = seeds, marker = mean +/- sd)")
    return _save(fig, out_dir, f"S1_mae_by_variant_{split}")


# ---------------------------------------------------------------- S2

def paired_stats(runs, ref, name, mode, seeds, split, n_boot=2000, rng=None):
    """Per-sample error difference (variant - ref), averaged over seeds, so samples are the unit of resampling."""
    D = []
    for s in seeds:
        a, b = runs[name]["per"][(mode, s)], runs[ref]["per"][(mode, s)]
        m = a["split"] == split
        D.append(a.loc[m, "router_err"].values - b.loc[m, "router_err"].values)
    D = np.stack(D)  # [seeds, n]
    d = D.mean(0)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    return {"mean_diff": float(d.mean()), "ci_lo": float(np.quantile(boot, 0.025)),
            "ci_hi": float(np.quantile(boot, 0.975)), "wilcoxon_p": p,
            "frac_samples_changed": float((np.abs(d) > 1e-9).mean()), "seed_diffs": D.mean(1)}


def plot_paired(stats, modes, others, split, colors, ref, out_dir):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / max(len(others), 1)
    for j, name in enumerate(others):
        for i, m in enumerate(modes):
            st = stats[(name, m)]
            x = i + (j - (len(others) - 1) / 2) * w
            ax.scatter(np.full(len(st["seed_diffs"]), x), st["seed_diffs"], s=14, color=colors[name], alpha=0.45,
                       linewidths=0, zorder=2)
            ax.errorbar(x, st["mean_diff"], yerr=[[st["mean_diff"] - st["ci_lo"]], [st["ci_hi"] - st["mean_diff"]]],
                        fmt="o", ms=7, color=colors[name], mec="white", mew=1.5, capsize=3, lw=1.5, zorder=3,
                        label=f"{name} - {ref}" if i == 0 else None)
            star = "*" if st["wilcoxon_p"] < 0.05 else ""
            ax.annotate(f"p={st['wilcoxon_p']:.2g}{star}", (x, st["ci_hi"]), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=7, color="#555550")
    ax.axhline(0, color="#333330", lw=1, zorder=1)
    _mode_ticks(ax, modes)
    ax.set_ylabel(f"router error difference (days)\n> 0: worse than {ref}")
    ax.legend(frameon=False)
    _style(ax)
    ax.set_title(f"Paired per-sample error vs {ref} state ({split}); marker = mean, 95% bootstrap CI over samples; "
                 f"dots = seeds", fontsize=10)
    return _save(fig, out_dir, f"S2_paired_diff_{split}")


# ---------------------------------------------------------------- S3

def plot_curves(runs, modes, colors, out_dir, key="val_greedy_mae"):
    fig, axes = plt.subplots(1, len(modes), figsize=(4 * len(modes), 3.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], modes):
        for name, r in runs.items():
            hs = [h for h in r["logs"]["router"].get(m, {}).values() if h]
            if not hs:
                continue
            L = max(len(h) for h in hs)
            A = np.full((len(hs), L), np.nan)
            for j, h in enumerate(hs):
                A[j, :len(h)] = [row[key] for row in h]
            n = (~np.isnan(A)).sum(0)
            mu, sd, x = np.nanmean(A, 0), np.nanstd(A, 0), np.arange(1, L + 1)
            keep = n >= max(2, len(hs) // 2)  # drop the tail where most seeds have already early-stopped
            ax.plot(x[keep], mu[keep], color=colors[name], lw=2, label=name)
            ax.fill_between(x[keep], (mu - sd)[keep], (mu + sd)[keep], color=colors[name], alpha=0.15, lw=0)
        ax.set_title(METHOD_LABELS.get(m, m))
        ax.set_xlabel("epoch")
        _style(ax)
    axes[0][0].set_ylabel(key.replace("_", " ") + " (days)")
    axes[0][0].legend(title="state input", frameon=False)
    fig.suptitle("Learning curves by state input (mean +/- sd over seeds, shown while >= half the seeds still run)")
    return _save(fig, out_dir, "S3_learning_curves")


# ---------------------------------------------------------------- S4

def agreement(runs, ref, name, mode, seeds, split):
    out = []
    for s in seeds:
        a, b = runs[name]["per"][(mode, s)], runs[ref]["per"][(mode, s)]
        m = a["split"] == split
        out.append(float((a.loc[m, "router_head"].values == b.loc[m, "router_head"].values).mean()))
    return np.array(out)


def seed_floor(runs, ref, mode, seeds, split):
    """real vs real with a different seed: how much routing changes from seed noise alone."""
    out = []
    for s, t in itertools.combinations(seeds, 2):
        a, b = runs[ref]["per"][(mode, s)], runs[ref]["per"][(mode, t)]
        m = a["split"] == split
        out.append(float((a.loc[m, "router_head"].values == b.loc[m, "router_head"].values).mean()))
    return np.array(out)


def plot_agreement(agree, floor, modes, others, split, colors, ref, out_dir):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    groups = [(f"{ref} vs {ref}, other seed", REF_COLOR, floor)] + \
             [(f"{n} vs {ref}, same seed", colors[n], {m: agree[(n, m)] for m in modes}) for n in others]
    w = 0.8 / len(groups)
    for j, (label, c, vals) in enumerate(groups):
        for i, m in enumerate(modes):
            v = vals[m]
            x = i + (j - (len(groups) - 1) / 2) * w
            ax.scatter(np.full(len(v), x), v, s=14, color=c, alpha=0.45, linewidths=0, zorder=2)
            ax.errorbar(x, v.mean(), yerr=v.std() if len(v) > 1 else None, fmt="o", ms=7, color=c, mec="white",
                        mew=1.5, capsize=3, lw=1.5, zorder=3, label=label if i == 0 else None)
    _mode_ticks(ax, modes)
    ax.set_ylim(top=1.01)
    ax.set_ylabel("share of samples routed to the same head")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax)
    ax.set_title(f"Routing agreement with {ref} ({split}); above grey = closer than seed noise", fontsize=10)
    return _save(fig, out_dir, f"S4_routing_agreement_{split}")


# ---------------------------------------------------------------- S5

def plot_head_choice(runs, modes, seeds, split, out_dir):
    names = list(runs)
    fig, axes = plt.subplots(1, len(modes), figsize=(3.2 * len(modes), 4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], modes):
        bottom = np.zeros(len(names))
        F = np.array([[np.mean([np.mean(df.loc[df["split"] == split, "router_head"].values == k)
                                for df in (r["per"][(m, s)] for s in seeds)]) for k in range(3)]
                      for r in runs.values()])  # [variants, 3]
        for k in range(3):
            ax.bar(range(len(names)), F[:, k], bottom=bottom, color=HEAD_COLORS[k], width=0.7,
                   edgecolor="white", linewidth=2, label=HEAD_LABELS[k])
            for i, f in enumerate(F[:, k]):
                if f >= 0.08:
                    ax.text(i, bottom[i] + f / 2, f"{f:.0%}", ha="center", va="center", fontsize=8, color="white")
            bottom += F[:, k]
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_title(METHOD_LABELS.get(m, m), fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel(f"share of {split} samples (mean over seeds)")
    axes[0][-1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1, 1), loc="upper left")
    fig.suptitle(f"Which head the router picks, by state input ({split})")
    return _save(fig, out_dir, f"S5_head_choice_{split}")


# ---------------------------------------------------------------- driver

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir ...; the first is the reference")
    ap.add_argument("--plot_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    a = ap.parse_args(argv)

    runs = dict(x.split("=", 1) for x in a.runs)
    runs = {k: load_run(v) for k, v in runs.items()}
    names = list(runs)
    ref, others = names[0], names[1:]
    for n in names:
        c = runs[n]["cfg"]
        print(f"{n}: router_state={c['router_state']} fill={c.get('router_state_fill', 'real')} "
              f"random_order={c['random_order']} seeds={c['seeds']}")
    modes = [m for m in runs[ref]["cfg"]["modes"] if all(m in runs[n]["cfg"]["modes"] for n in names)]
    seeds = [s for s in runs[ref]["cfg"]["seeds"] if all(s in runs[n]["cfg"]["seeds"] for n in names)]
    check_same_heads({n: {"per": {k: v for k, v in r["per"].items() if k[0] in modes and k[1] in seeds}}
                      for n, r in runs.items()}, ref)

    colors = color_of(names)
    out = Path(a.plot_dir)
    rng = np.random.default_rng(a.seed)
    written = plot_curves(runs, modes, colors, out)
    for split in a.splits:
        written += plot_mae(runs, modes, split, colors, out)
        written += plot_head_choice(runs, modes, seeds, split, out)
        if not others:
            continue
        stats = {(n, m): paired_stats(runs, ref, n, m, seeds, split, rng=rng) for n in others for m in modes}
        agree = {(n, m): agreement(runs, ref, n, m, seeds, split) for n in others for m in modes}
        floor = {m: seed_floor(runs, ref, m, seeds, split) for m in modes}
        written += plot_paired(stats, modes, others, split, colors, ref, out)
        written += plot_agreement(agree, floor, modes, others, split, colors, ref, out)

        rows = []
        for n in names:
            s = runs[n]["summary"]
            s = s[s["split"] == split]
            for m in modes:
                v = s[s["method"] == m]
                row = {"variant": n, "mode": m, **{f"{c}_mean": v[c].mean() for c, _ in METRICS},
                       **{f"{c}_sd": v[c].std() for c, _ in METRICS}}
                if n != ref:
                    st = stats[(n, m)]
                    row.update({f"diff_vs_{ref}": st["mean_diff"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                                "wilcoxon_p": st["wilcoxon_p"], "frac_samples_changed": st["frac_samples_changed"],
                                f"agree_with_{ref}": agree[(n, m)].mean(), "seed_noise_agree": floor[m].mean()})
                rows.append(row)
        tab = pd.DataFrame(rows)
        out.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out / f"state_ablation_{split}.csv", index=False)
        print(f"\n== {split}")
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {len(written)} plot files to {out}")


if __name__ == "__main__":
    main()
