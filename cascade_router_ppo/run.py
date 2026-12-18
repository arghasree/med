"""Stages A-D end to end with the actor-critic PPO router. Same pipeline / outputs as cascade_router.run.

    python -m cascade_router_ppo.run --data <splits.npz | table.csv> --run_name <name> \
        [--ac_width 64 --ac_depth 2 --modes ppo ...]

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

from cascade_router.data import load_splits
from cascade_router.router import T, Scaler, expected_mae, grad_check, make_router_data, mae_breakdown, route_eval
from cascade_router.run import FIXED, SPLITS, check_bounds, per_sample_frame, router_context, summarise
from cascade_router.stages import build_cascade_data
from cascade_router.utils import seed_everything

from . import plots
from .config import parse_args
from .models import ActorCritic
from .ppo import train_ppo


def new_policy(cfg, data):
    return ActorCritic(data.C.shape[1], emb_dim=cfg.emb_dim, width=cfg.ac_width, depth=cfg.ac_depth, n_steps=T,
                       state=cfg.router_state, state_fill=cfg.router_state_fill).to(cfg.device)


def run_gradcheck(cfg, dtr, dva, seed):
    """Only if --gc_seeds is set: RLOO-vs-exact estimator check on the actor head of the actor-critic net."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(dtr), generator=g)[:cfg.gc_batch].to(cfg.device)
    seed_everything(seed)
    policy = new_policy(cfg, dtr)
    out = {"init": grad_check(policy, dtr, idx, cfg.gc_Ms, cfg.gc_reps, seed)}
    tcfg = replace(cfg, router_epochs=cfg.gc_train_epochs, router_patience=10 ** 9)
    policy, _ = train_ppo(policy, dtr, dva, "exact", tcfg, seed)
    out["trained"] = grad_check(policy, dtr, idx, cfg.gc_Ms, cfg.gc_reps, seed + 1)
    return out


def main(argv=None):
    cfg = parse_args(argv)
    run_dir = Path(cfg.out_root) / cfg.run_name
    plot_dir = Path(cfg.plot_root) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))

    print(f"device: {cfg.device}" + (f" ({torch.cuda.get_device_name(cfg.device)})" if cfg.device.startswith("cuda") else ""))
    print(f"actor-critic: depth {cfg.ac_depth} x width {cfg.ac_width}; modes {cfg.modes}")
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

        if seed in cfg.gc_seeds and cfg.router_state_fill != "random":
            logs["gradcheck"][key] = run_gradcheck(cfg, data["train"], data["val"], seed)

        for mode in cfg.modes:
            seed_everything(seed)
            policy, hist = train_ppo(new_policy(cfg, data["train"]), data["train"], data["val"], mode, cfg, seed)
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
            print(f"[seed {seed} {mode}] {len(hist)} epochs, best val greedy MAE {min(sel):.2f}", flush=True)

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
