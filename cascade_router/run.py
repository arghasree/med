"""Stages A-D end to end. Run the smoke tests first (python -m cascade_router.smoke_tests).

    python -m cascade_router.run --data <splits.npz | table.csv> --run_name <name> [--<flag> <value> ...]

Writes to runs/<run_name>/: config.json, logs.json, summary.csv, summary_agg.csv,
per_sample_<mode>_seed<s>.csv, model state dicts; plots to plots/<run_name>/.
"""
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import plots
from .config import parse_args
from .data import load_splits
from .models import SwitchPolicy
from .router import (T, Scaler, expected_mae,grad_check, make_router_data, mae_breakdown, route_eval,
                     train_router)
from .stages import build_cascade_data
from .utils import seed_everything

SPLITS = ("train", "val", "test")
FIXED = (("base", 0), ("head1", 1), ("head2", 2))
METRICS = ("mae_all", "mae_pre", "mae_term")


def router_context(part, how):
    if how == "z":
        return part["Z"]
    if how == "x":
        return part["X"]
    if how == "none":
        return np.zeros((len(part["Y"]), 0), np.float32)
    raise ValueError(f"unknown router_ctx {how!r}")


def new_policy(cfg, data):
    return SwitchPolicy(data.C.shape[1], emb_dim=cfg.emb_dim, hidden=cfg.router_hidden, n_steps=T,
                        state=cfg.router_state, state_fill=cfg.router_state_fill).to(cfg.device)


def per_sample_frame(split, part, data, ev):
    err = data.err.cpu().numpy()
    head = ev["head"].cpu().numpy()
    P = ev["P_win"].cpu().numpy()
    n = len(head)
    ar = np.arange(n)
    df = pd.DataFrame({
        "i": ar, "split": split,
        "fold_id": part.get("fold", np.full(n, -1)),
        "Y": part["Y"],
        **{f"yhat_{k}": part["YH"][:, k] for k in range(3)},
        "wta_assign": part.get("wta", np.full(n, -1)),
        "oracle_head": err.argmin(1),
        "router_head": head,
        **{f"P_win_{k}": P[:, k] for k in range(3)},
        "p_match1": ev["p1"].cpu().numpy(), "p_match2": ev["p2"].cpu().numpy(),
        "router_err": err[ar, head], "oracle_err": err.min(1), "base_err": err[:, 0],
    })
    for j in range(part["Z"].shape[1]):  # raw Z, for the PCA plot (P9)
        df[f"z_{j}"] = part["Z"][:, j]
    return df


def check_bounds(data, head, mode, seed):
    """T8 on ROUTER_TRAIN: oracle MAE <= router MAE <= worst single-head MAE."""
    err = data.err.cpu().numpy()
    oracle, router = err.min(1).mean(), err[np.arange(len(head)), head].mean()
    worst = err.mean(0).max()
    ok = oracle <= router + 1e-6 and router <= worst + 1e-6
    print(f"[T8 {mode} seed {seed}] oracle {oracle:.2f} <= router {router:.2f} <= worst head {worst:.2f}: "
          f"{'ok' if ok else 'VIOLATED'}")


def run_gradcheck(cfg, dtr, dva, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(dtr), generator=g)[:cfg.gc_batch].to(cfg.device)
    seed_everything(seed)
    policy = new_policy(cfg, dtr)
    out = {"init": grad_check(policy, dtr, idx, cfg.gc_Ms, cfg.gc_reps, seed)}
    for e in cfg.gc_is_eps:
        out[f"init IS eps={e}"] = grad_check(policy, dtr, idx, cfg.gc_Ms, cfg.gc_reps, seed + 2, eps=e)
    tcfg = replace(cfg, router_epochs=cfg.gc_train_epochs, router_patience=10 ** 9)
    policy, _ = train_router(policy, dtr, dva, "exact", tcfg, seed)
    out["trained"] = grad_check(policy, dtr, idx, cfg.gc_Ms, cfg.gc_reps, seed + 1)
    for tag, r in out.items():
        print(f"[gradcheck seed {seed} {tag}] {'PASS' if r['passed'] else 'FAIL'} slope {r['slope']:.2f} "
              + " ".join(f"M={x['M']}:cos={x['cos']:.4f}" for x in r["rows"]))
    return out


def summarise(df):
    agg = df.groupby(["split", "method"])[list(METRICS)].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def main(argv=None):
    cfg = parse_args(argv)
    run_dir = Path(cfg.out_root) / cfg.run_name
    plot_dir = Path(cfg.plot_root) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))

    print(f"device: {cfg.device}" + (f" ({torch.cuda.get_device_name(cfg.device)})" if cfg.device.startswith("cuda") else ""))
    splits = load_splits(cfg)
    logs = {"router": {m: {} for m in cfg.modes}, "stageB": {}, "gradcheck": {}, "cascade": {}}
    rows = []
    for seed in cfg.seeds:
        key = str(seed)
        seed_everything(seed)
        cd = build_cascade_data(splits, cfg, seed)
        logs["stageB"][key] = cd["logs"]["stageB_full"]["win_frac"]
        logs["cascade"][key] = cd["logs"]
        torch.save(cd["cascade"].state_dict(), run_dir / f"cascade_full_seed{seed}.pt")

        ctx = {s: router_context(cd[s], cfg.router_ctx) for s in SPLITS}
        scaler = Scaler(ctx["train"], cd["train"]["YH"])
        data = {s: make_router_data(ctx[s], cd[s]["YH"], cd[s]["Y"], scaler, cfg.reward_fn, cd["loss_fn"],
                                    cfg.device) for s in SPLITS}

        for s in SPLITS:
            err = data[s].err.cpu().numpy()
            for name, k in FIXED:
                rows.append({"seed": seed, "method": name, "split": s, **mae_breakdown(err[:, k], cd[s]["Y"], cfg.tau)})
            rows.append({"seed": seed, "method": "oracle", "split": s, **mae_breakdown(err.min(1), cd[s]["Y"], cfg.tau)})

        # random state fill makes every policy call noisy, so exact vs RLOO gradients are not comparable
        if seed in cfg.gc_seeds and cfg.router_state_fill != "random":
            logs["gradcheck"][key] = run_gradcheck(cfg, data["train"], data["val"], seed)

        for mode in cfg.modes:
            seed_everything(seed)
            policy, hist = train_router(new_policy(cfg, data["train"]), data["train"], data["val"], mode, cfg, seed)
            logs["router"][mode][key] = hist
            torch.save(policy.state_dict(), run_dir / f"router_{mode}_seed{seed}.pt")
            frames = []
            for s in SPLITS:
                ev = route_eval(policy, data[s])
                head = ev["head"].cpu().numpy()
                err = data[s].err.cpu().numpy()
                rows.append({"seed": seed, "method": mode, "split": s,
                             **mae_breakdown(err[np.arange(len(head)), head], cd[s]["Y"], cfg.tau),
                             "exp_mae": expected_mae(ev, data[s])})
                frames.append(per_sample_frame(s, cd[s], data[s], ev))
                if s == "train":
                    check_bounds(data[s], head, mode, seed)
            pd.concat(frames, ignore_index=True).to_csv(run_dir / f"per_sample_{mode}_seed{seed}.csv", index=False)
            sel = [h["val_greedy_mae"] for h in hist if h["selecting"]] or [h["val_greedy_mae"] for h in hist]
            print(f"[seed {seed} {mode}] {len(hist)} epochs, best val greedy MAE (after exploration) {min(sel):.2f}")

        (run_dir / "logs.json").write_text(json.dumps(logs))
        pd.DataFrame(rows).to_csv(run_dir / "summary.csv", index=False)

    agg = summarise(pd.DataFrame(rows))
    agg.to_csv(run_dir / "summary_agg.csv", index=False)
    print(agg[agg["split"] == "test"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    mode = cfg.plot_mode if cfg.plot_mode in cfg.modes else cfg.modes[0]
    seed = cfg.plot_seed if cfg.plot_seed in cfg.seeds else cfg.seeds[0]
    written = plots.make_all(run_dir, plot_dir, mode=mode, seed=seed)
    print(f"wrote {len(written)} plot files to {plot_dir}")


if __name__ == "__main__":
    main()
