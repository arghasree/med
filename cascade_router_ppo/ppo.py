"""Actor-critic PPO for the sequential tournament router.

Episode (same MDP as cascade_router.router): head 0 is champion; at match t = 1..T the judge sees
s_t = (context, champion, challenger, predictions, t, a_{t-1}) and switches with P = sigmoid(actor(s_t)).
Reward is only at the end: r_T = R[final champion] (= -|err| in days for reward_fn "abs"), r_t = 0 before.

Per batch of router_bs samples:
  1. roll out M episodes per sample with the current policy (on-policy, no grad), store logp_old, V_old
  2. GAE(gamma, lambda) per step -> advantages A_t, returns G_t = A_t + V_old(s_t)
  3. ppo_epochs passes (ppo_minibatches each) of
        L = -mean min(r A, clip(r, 1 - clip_eps, 1 + clip_eps) A) + vf_coef * mean (V - G)^2 - beta * H
     with r = pi(a|s) / pi_old(a|s); actor and critic share the trunk, so one loss / one optimiser.
Entropy weight beta follows the plain-"rloo" schedule (beta0 annealed linearly to 0 over beta_anneal_epochs).
Rewards are divided by the sd of the train rewards (reward_scale "std") so the critic regresses O(1) targets.
Checkpoint selection / early stopping / logging are those of cascade_router.router.train_router.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from cascade_router.router import (N_HEADS, T, expected_mae, greedy_mae, make_orders, route_eval,
                                   train_router)
from cascade_router.utils import batches

PPO_MODES = ("ppo",)


def reward_scale(dtr, how):
    if how == "std":
        return float(dtr.R.std().clamp_min(1e-6))
    if how == "none":
        return 1.0
    raise ValueError(f"unknown reward_scale {how!r}; expected 'std' | 'none'")


@torch.no_grad()
def ppo_rollout(policy, data, idx, M, order, gen, r_scale, gamma=1.0, lam=0.95):
    """M on-policy episodes per sample. Returns a dict of [T, n] step tensors (n = B * M) plus episode info."""
    i = idx.repeat_interleave(M)
    n = i.numel()
    dev = data.Y.device
    C, YHs = data.C[i], data.YHs[i]
    champ = order[:, 0].clone()
    prev = torch.zeros_like(champ)
    S = {k: [] for k in ("champ", "chal", "prev", "a", "logp", "v", "ent")}
    for t in range(1, T + 1):
        chal = order[:, t]
        logit, v = policy.forward_ac(C, champ, chal, YHs, t, prev)
        p = torch.sigmoid(logit)
        a = (torch.rand(n, generator=gen).to(device=dev, dtype=p.dtype) < p).to(p.dtype)
        lp1, lp0 = F.logsigmoid(logit), F.logsigmoid(-logit)
        for k, x in (("champ", champ), ("chal", chal), ("prev", prev), ("a", a),
                     ("logp", a * lp1 + (1 - a) * lp0), ("v", v), ("ent", -(p * lp1 + (1 - p) * lp0))):
            S[k].append(x)
        champ = torch.where(a.bool(), chal, champ)
        prev = 1 + a.long()
    S = {k: torch.stack(v) for k, v in S.items()}
    R = data.R[i, champ]
    adv = torch.zeros_like(S["v"])
    gae = torch.zeros_like(R)
    for t in reversed(range(T)):
        last = t == T - 1
        r = R / r_scale if last else torch.zeros_like(R)
        v_next = torch.zeros_like(R) if last else S["v"][t + 1]
        delta = r + gamma * v_next - S["v"][t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    S.update(adv=adv, ret=adv + S["v"], C=C, YHs=YHs, R=R, final=champ)
    return S


def ppo_update(policy, opt, S, cfg, beta, gen):
    """ppo_epochs x ppo_minibatches clipped-surrogate steps on one rollout. Returns averaged stats."""
    n = S["R"].numel()
    dev = S["R"].device
    n_mb = max(1, min(cfg.ppo_minibatches, n))
    st = {"pg_loss": [], "v_loss": [], "ent": [], "approx_kl": [], "clip_frac": []}
    stop = False
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        for mb in perm.chunk(n_mb):
            A = S["adv"][:, mb]
            if cfg.ppo_adv_norm and A.numel() > 1:
                A = (A - A.mean()) / (A.std() + 1e-8)
            pg, vl, ent, kl, cf = 0.0, 0.0, 0.0, 0.0, 0.0
            for t in range(1, T + 1):
                s = t - 1
                logit, v = policy.forward_ac(S["C"][mb], S["champ"][s, mb], S["chal"][s, mb], S["YHs"][mb], t,
                                             S["prev"][s, mb])
                a = S["a"][s, mb]
                lp1, lp0 = F.logsigmoid(logit), F.logsigmoid(-logit)
                logp = a * lp1 + (1 - a) * lp0
                log_ratio = logp - S["logp"][s, mb]
                ratio = log_ratio.exp()
                surr = torch.minimum(ratio * A[s], ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * A[s])
                pg = pg - surr.mean() / T
                ret = S["ret"][s, mb]
                if cfg.vf_clip > 0:
                    v_old = S["v"][s, mb]
                    v_cl = v_old + (v - v_old).clamp(-cfg.vf_clip, cfg.vf_clip)
                    vl = vl + torch.maximum((v - ret) ** 2, (v_cl - ret) ** 2).mean() / T
                else:
                    vl = vl + ((v - ret) ** 2).mean() / T
                p = torch.sigmoid(logit)
                ent = ent - (p * lp1 + (1 - p) * lp0).mean()  # summed over steps, as the RLOO path entropy
                with torch.no_grad():
                    kl += ((ratio - 1) - log_ratio).mean().item() / T
                    cf += ((ratio - 1).abs() > cfg.clip_eps).float().mean().item() / T
            loss = pg + cfg.vf_coef * vl - beta * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
            opt.step()
            st["pg_loss"].append(float(pg)); st["v_loss"].append(float(vl)); st["ent"].append(float(ent))
            st["approx_kl"].append(kl); st["clip_frac"].append(cf)
            if cfg.target_kl > 0 and kl > cfg.target_kl:
                stop = True
                break
        if stop:
            break
    return {k: float(np.mean(v)) for k, v in st.items()}


def explained_variance(v, ret):
    var = ret.var()
    return float(1 - (ret - v).var() / var) if var > 1e-12 else float("nan")


def train_ppo(policy, dtr, dva, mode, cfg, seed):
    """PPO for mode "ppo"; any cascade_router mode ("rloo", "exact", ...) is passed to its train_router, so the
    same actor-critic network can also be trained by those (the critic head is then simply unused)."""
    if mode not in PPO_MODES:
        return train_router(policy, dtr, dva, mode, cfg, seed)
    if cfg.router_state_fill == "random":
        print("[ppo] warning: router_state_fill=random re-draws the state noise on every call, "
              "so pi_old and pi are evaluated on different inputs and the PPO ratio is noisy")
    dev = dtr.Y.device
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.router_lr, weight_decay=cfg.router_wd)
    r_scale = reward_scale(dtr, cfg.reward_scale)
    E = cfg.router_epochs
    best, best_state, bad, hist = (float("inf"), float("inf")), None, 0, []
    nan = float("nan")
    for ep in range(E):
        beta = cfg.beta0 * max(0.0, 1 - ep / cfg.beta_anneal_epochs) if cfg.beta_anneal_epochs > 0 else 0.0
        st = {"ent": [], "beh": np.zeros(N_HEADS), "ev": [], "upd": []}
        policy.train()
        for b in batches(len(dtr), cfg.router_bs, gen):
            idx = b.to(dev)
            order = make_orders(idx.numel() * cfg.M, cfg.random_order, gen, dev)
            S = ppo_rollout(policy, dtr, idx, cfg.M, order, gen, r_scale, cfg.gamma, cfg.gae_lambda)
            st["ent"].append(S["ent"].sum(0).mean().item())
            st["beh"] += np.bincount(S["final"].cpu().numpy(), minlength=N_HEADS)
            st["ev"].append(explained_variance(S["v"].reshape(-1), S["ret"].reshape(-1)))
            st["upd"].append(ppo_update(policy, opt, S, cfg, beta, gen))

        ev_tr, ev_va = route_eval(policy, dtr), route_eval(policy, dva)
        frac = np.bincount(ev_va["head"].cpu().numpy(), minlength=N_HEADS) / len(dva)
        beh = st["beh"] / max(st["beh"].sum(), 1)
        upd = {k: float(np.mean([u[k] for u in st["upd"]])) for k in st["upd"][0]}
        row = {"epoch": ep + 1, "eps": 0.0, "beta": beta, "selecting": True, "hold_end": 0.0, "explore_end": 0.0,
               "train_exp_mae": expected_mae(ev_tr, dtr), "train_greedy_mae": greedy_mae(ev_tr, dtr),
               "val_greedy_mae": greedy_mae(ev_va, dva), "val_exp_mae": expected_mae(ev_va, dva),
               "val_path_entropy": float(ev_va["H_path"].mean()),
               "train_rollout_entropy": float(np.mean(st["ent"])),
               "rho_mean": nan, "rho_max": nan, "ess_frac": nan,
               "explained_var": float(np.nanmean(st["ev"])) if not all(np.isnan(st["ev"])) else nan,
               "reward_scale": r_scale, **upd,
               **{f"val_frac_{k}": float(frac[k]) for k in range(N_HEADS)},
               **{f"beh_frac_{k}": float(beh[k]) for k in range(N_HEADS)}}
        hist.append(row)
        key = (row["val_greedy_mae"], row["val_exp_mae"])
        if best_state is None or key < best:
            best, best_state, bad = key, copy.deepcopy(policy.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.router_patience:
                break
    policy.load_state_dict(best_state)
    return policy, hist
