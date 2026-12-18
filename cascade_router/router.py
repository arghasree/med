"""Sequential tournament router: head 0 is champion, plays head 1, the winner plays head 2.

Training modes:
  "rloo"           REINFORCE + leave-one-out baseline, on-policy
  "rloo_explore"   same, but rollouts come from the behaviour policy b_t = (1 - eps) p_theta + eps q_t
                   (importance-weighted), with an eps / beta exploration schedule
  "exact"          enumerate the 2^T paths
  "exact_entropy"  exact + path-entropy bonus on the same schedule
  "supervised"     teacher-forced BCE on "was switching the better move"
"""
import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .utils import batches

N_HEADS = 3
ORDER = (0, 1, 2)
T = len(ORDER) - 1
EXPLORE_MODES = ("rloo_explore", "exact_entropy")
ROLLOUT_MODES = ("rloo", "rloo_explore")


@dataclass
class RouterData:
    C: torch.Tensor    # [N, dc] scaled context (standardised X by default)
    YHs: torch.Tensor  # [N, 3] scaled predictions (policy input)
    YH: torch.Tensor   # [N, 3] predictions in days
    Y: torch.Tensor    # [N] days
    R: torch.Tensor    # [N, 3] reward of picking head k, raw days
    err: torch.Tensor  # [N, 3] |YH - Y|

    def __len__(self):
        return self.Y.shape[0]


class Scaler:
    """Train-split stats. One mean/sd for all YHAT columns so differences between heads stay meaningful."""

    def __init__(self, C, YH):
        C, YH = np.asarray(C, np.float64), np.asarray(YH, np.float64)
        self.c_mu, self.c_sd = C.mean(0), np.maximum(C.std(0), 1e-6)
        self.y_mu, self.y_sd = float(YH.mean()), float(max(YH.std(), 1e-6))

    def ctx(self, C):
        return (np.asarray(C, np.float64) - self.c_mu) / self.c_sd

    def yh(self, YH):
        return (np.asarray(YH, np.float64) - self.y_mu) / self.y_sd


def make_router_data(C, YH, Y, scaler, reward_fn="abs", loss_fn=None, device="cpu", dtype=torch.float32):
    def t(a):
        return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)

    YH_t, Y_t = t(YH), t(Y)
    err = (YH_t - Y_t[:, None]).abs()
    if reward_fn == "abs":
        R = -err
    elif reward_fn == "asym":
        R = -torch.stack([loss_fn(YH_t[:, k], Y_t) for k in range(N_HEADS)], 1)
    else:
        raise ValueError(f"unknown reward_fn {reward_fn!r}")
    return RouterData(C=t(scaler.ctx(C)), YHs=t(scaler.yh(YH)), YH=YH_t, Y=Y_t, R=R, err=err)


def make_orders(n, random_order=False, gen=None, device="cpu"):
    """[n, 3] play order per episode. Head 0 always starts as champion; RANDOM_ORDER swaps heads 1 and 2."""
    o = torch.tensor(ORDER).repeat(n, 1)
    if random_order:
        flip = torch.rand(n, generator=gen) < 0.5
        o[flip, 1] = ORDER[2]
        o[flip, 2] = ORDER[1]
    return o.to(device)


# ---------------------------------------------------------------- exploration schedule

def q_switch(t):
    """Exploration P(switch) at match t (1-based): uniform over heads, each wins 1/(T+1) of the time."""
    return 1.0 / (t + 1)


def explore_schedule(ep, E, cfg):
    """(eps, beta scale) at 0-based epoch ep of E. eps: held at eps_start for the first eps_hold * E epochs,
    then linear to eps_end at explore_frac * E. beta scale: linear 1 -> 0 over [0, explore_frac * E]."""
    hold, end = cfg.eps_hold * E, cfg.explore_frac * E
    if ep < hold:
        eps = cfg.eps_start
    elif ep >= end:
        eps = cfg.eps_end
    else:
        eps = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * (ep - hold) / (end - hold)
    beta_scale = max(0.0, 1 - ep / end) if end > 0 else 0.0
    return float(eps), float(beta_scale)


def beta_start(mode, cfg):
    """Entropy weight at epoch 0. Rewards are in days, entropy in nats -> days-per-nat unless advantages are normalised."""
    if mode == "rloo_explore" and cfg.adv_norm:
        return cfg.beta_start_norm
    return cfg.beta_start_days


# ---------------------------------------------------------------- RLOO (+ importance sampling)

def rollout(policy, data, idx, M, order=None, gen=None, eps=0.0, rho_max=10.0):
    """Sample from b_t = (1 - eps) p_theta + eps q_t; learn about p_theta.
    Returns R, log pi_theta(path), rho (clamped, no grad), entropy, final champion -- all [B, M].
    eps = 0 is exactly on-policy (rho == 1)."""
    B = idx.numel()
    i = idx.repeat_interleave(M)
    n = i.numel()
    dev = data.Y.device
    if order is None:
        order = make_orders(n, device=dev)
    champ = order[:, 0].clone()
    logp = data.Y.new_zeros(n)
    log_rho = data.Y.new_zeros(n)
    ent = data.Y.new_zeros(n)
    C, YHs = data.C[i], data.YHs[i]
    prev = torch.zeros_like(champ)  # a_{t-1}: 0 none, 1 stayed, 2 switched
    for t in range(1, T + 1):
        chal = order[:, t]
        logit = policy(C, champ, chal, YHs, t, prev)
        p = torch.sigmoid(logit)
        bt =(1 - eps) * p.detach() + eps * q_switch(t) if eps > 0 else p.detach()
        a = (torch.rand(n, generator=gen).to(device=dev, dtype=p.dtype) < bt).to(p.dtype)
        lp1, lp0 = F.logsigmoid(logit), F.logsigmoid(-logit)  # stable log p, log(1 - p)
        logp = logp + a * lp1 + (1 - a) * lp0
        if eps > 0:
            lb = a * torch.log(bt.clamp_min(1e-12)) + (1 - a) * torch.log((1 - bt).clamp_min(1e-12))
            log_rho = log_rho + (a * lp1 + (1 - a) * lp0).detach() - lb
        ent = ent - (p * lp1 + (1 - p) * lp0)
        champ = torch.where(a.bool(), chal, champ)
        prev = 1 + a.long()
    R = data.R[i, champ]
    rho = log_rho.exp().clamp(max=rho_max)
    return R.view(B, M), logp.view(B, M), rho.view(B, M), ent.view(B, M), champ.view(B, M)


def rloo_loss(policy, data, idx, M=8, beta=0.0, order=None, gen=None, eps=0.0, adv_norm=False, rho_max=10.0):
    """Returns (loss, stats). The leave-one-out baseline stays unbiased under IS: it never uses sample i's action."""
    assert M >= 2, "RLOO needs M >= 2"
    R, logp, rho, ent, champ = rollout(policy, data, idx, M, order, gen, eps, rho_max)
    b = (R.sum(1, keepdim=True) - R) / (M - 1)
    adv = (R - b).detach()
    if adv_norm:
        adv = adv / (adv.std() + 1e-6)
    loss = -(rho * adv * logp).mean() - beta * ent.mean()
    return loss, {"adv": adv, "rho": rho, "ent": ent, "champ": champ}


# ---------------------------------------------------------------- exact

def enumerate_paths(policy, data, idx, order=None):
    """{path tuple: (prob [B], final champion [B])} over all 2^T paths; prefixes share policy calls."""
    B = idx.numel()
    if order is None:
        order = make_orders(B, device=data.Y.device)
    C, YHs = data.C[idx], data.YHs[idx]
    level = {(): (data.Y.new_ones(B), order[:, 0])}
    for t in range(1, T + 1):
        chal = order[:, t]
        nxt = {}
        for path, (prob, champ) in level.items():
            prev = torch.full_like(champ, 1 + path[-1] if path else 0)
            p = torch.sigmoid(policy(C, champ, chal, YHs, t, prev))
            nxt[path + (0,)] = (prob * (1 - p), champ)
            nxt[path + (1,)] = (prob * p, chal)
        level = nxt
    return level


def exact_J(policy, data, idx, order=None, paths=None):
    """Returns (J [B] = expected reward, total path probability [B])."""
    paths = paths if paths is not None else enumerate_paths(policy, data, idx, order)
    R = data.R[idx]
    J, total = 0.0, 0.0
    for prob, champ in paths.values():
        J = J + prob * R.gather(1, champ[:, None]).squeeze(1)
        total = total + prob
    return J, total


def path_entropy(paths):
    """H_path [B] = -sum_paths P(path) log P(path)."""
    return -sum(prob * torch.log(prob.clamp_min(1e-30)) for prob, _ in paths.values())


def p_win_from_paths(paths, B):
    P = 0.0
    for prob, champ in paths.values():  # one_hot rather than scatter_add: deterministic on CUDA
        P = P + prob[:, None] * F.one_hot(champ, N_HEADS).to(prob.dtype)
    return P


def exact_loss(policy, data, idx, order=None, beta=0.0):
    paths = enumerate_paths(policy, data, idx, order)
    loss = -exact_J(policy, data, idx, paths=paths)[0].mean()
    if beta:
        loss = loss - beta * path_entropy(paths).mean()
    return loss


# ---------------------------------------------------------------- supervised baseline

def supervised_loss(policy, data, idx, order=None, weighted=True):
    """Teacher-forced: label = 1[challenger has higher reward than champion]; champion follows the labels."""
    B = idx.numel()
    if order is None:
        order = make_orders(B, device=data.Y.device)
    C, YHs, R = data.C[idx], data.YHs[idx], data.R[idx]
    champ = order[:, 0]
    prev = torch.zeros_like(champ)
    total = 0.0
    for t in range(1, T + 1):
        chal = order[:, t]
        logit = policy(C, champ, chal, YHs, t, prev)
        gain = R.gather(1, chal[:, None]).squeeze(1) - R.gather(1, champ[:, None]).squeeze(1)
        lab = (gain > 0).to(logit.dtype)
        w = gain.abs() / gain.abs().mean().clamp_min(1e-8) if weighted else None
        total = total + F.binary_cross_entropy_with_logits(logit, lab, weight=w)
        champ = torch.where(lab.bool(), chal, champ)
        prev = 1 + lab.long()
    return total


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def greedy_route(policy, data, idx):
    order = make_orders(idx.numel(), device=data.Y.device)
    C, YHs = data.C[idx], data.YHs[idx]
    champ, ps = order[:, 0], []
    prev = torch.zeros_like(champ)
    for t in range(1, T + 1):
        chal = order[:, t]
        p = torch.sigmoid(policy(C, champ, chal, YHs, t, prev))
        ps.append(p)
        champ = torch.where(p > 0.5, chal, champ)
        prev = 1 + (p > 0.5).long()
    return champ, ps


@torch.no_grad()
def route_eval(policy, data):
    """Greedy head per sample, p along the greedy path, P_win and path entropy from exact enumeration (fixed order)."""
    policy.eval()
    idx = torch.arange(len(data), device=data.Y.device)
    head, ps = greedy_route(policy, data, idx)
    paths = enumerate_paths(policy, data, idx)
    return {"head": head, "p1": ps[0], "p2": ps[1], "P_win": p_win_from_paths(paths, len(data)),
            "H_path": path_entropy(paths)}


def expected_mae(ev, data):
    return float((ev["P_win"] * data.err).sum(1).mean())


def greedy_mae(ev, data):
    return float(data.err.gather(1, ev["head"][:, None]).mean())


def mae_breakdown(e, y, tau):
    e, y = np.asarray(e, float), np.asarray(y, float)
    pre = y < tau

    def f(m):
        return float(e[m].mean()) if m.any() else float("nan")

    return {"mae_all": f(np.ones_like(pre)), "mae_pre": f(pre), "mae_term": f(~pre)}


# ---------------------------------------------------------------- training

def train_router(policy, dtr, dva, mode, cfg, seed):
    """Adam + grad clipping, early stopping on val greedy MAE (ties broken by val expected MAE).
    Exploration modes: eps / beta follow explore_schedule, and checkpoint selection + patience start only once
    the exploration window (explore_frac * router_epochs) has ended."""
    dev = dtr.Y.device
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.router_lr, weight_decay=cfg.router_wd)
    E = cfg.router_epochs
    explore = mode in EXPLORE_MODES
    hold_end = cfg.eps_hold * E if explore else 0.0
    explore_end = cfg.explore_frac * E if explore else 0.0
    best, best_state, bad, hist = (float("inf"), float("inf")), None, 0, []
    nan = float("nan")
    for ep in range(E):
        if explore:
            eps, scale = explore_schedule(ep, E, cfg)
            beta = beta_start(mode, cfg) * scale
        else:
            eps = 0.0
            beta = cfg.beta0 * max(0.0, 1 - ep / cfg.beta_anneal_epochs) if cfg.beta_anneal_epochs > 0 else 0.0
        st = {"rho_sum": 0.0, "rho_n": 0, "rho_max": 0.0, "ess": [], "ent": [], "beh": np.zeros(N_HEADS)}
        policy.train()
        for b in batches(len(dtr), cfg.router_bs, gen):
            idx = b.to(dev)
            if mode in ROLLOUT_MODES:
                order = make_orders(idx.numel() * cfg.M, cfg.random_order, gen, dev)
                loss, s = rloo_loss(policy, dtr, idx, cfg.M, beta, order, gen, eps=eps,
                                    adv_norm=cfg.adv_norm and mode == "rloo_explore", rho_max=cfg.rho_max)
                rho = s["rho"].reshape(-1)
                st["rho_sum"] += rho.sum().item()
                st["rho_n"] += rho.numel()
                st["rho_max"] = max(st["rho_max"], rho.max().item())
                st["ess"].append((rho.sum() ** 2 / (rho ** 2).sum()).item() / rho.numel())
                st["ent"].append(s["ent"].mean().item())
                st["beh"] += np.bincount(s["champ"].reshape(-1).cpu().numpy(), minlength=N_HEADS)
            elif mode in ("exact", "exact_entropy"):
                loss = exact_loss(policy, dtr, idx, make_orders(idx.numel(), cfg.random_order, gen, dev),
                                  beta if mode == "exact_entropy" else 0.0)
            elif mode == "supervised":
                loss = supervised_loss(policy, dtr, idx, make_orders(idx.numel(), cfg.random_order, gen, dev),
                                       cfg.sup_weighted)
            else:
                raise ValueError(f"unknown mode {mode!r}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
            opt.step()

        ev_tr, ev_va = route_eval(policy, dtr), route_eval(policy, dva)
        frac = np.bincount(ev_va["head"].cpu().numpy(), minlength=N_HEADS) / len(dva)
        rolled = st["rho_n"] > 0
        beh = st["beh"] / max(st["beh"].sum(), 1)
        selecting = ep >= explore_end
        row = {"epoch": ep + 1, "eps": eps, "beta": beta, "selecting": selecting,
               "hold_end": hold_end, "explore_end": explore_end,
               "train_exp_mae": expected_mae(ev_tr, dtr), "train_greedy_mae": greedy_mae(ev_tr, dtr),
               "val_greedy_mae": greedy_mae(ev_va, dva), "val_exp_mae": expected_mae(ev_va, dva),
               "val_path_entropy": float(ev_va["H_path"].mean()),
               "train_rollout_entropy": float(np.mean(st["ent"])) if rolled else nan,
               "rho_mean": st["rho_sum"] / st["rho_n"] if rolled else nan,
               "rho_max": st["rho_max"] if rolled else nan,
               "ess_frac": float(np.mean(st["ess"])) if rolled else nan,
               **{f"val_frac_{k}": float(frac[k]) for k in range(N_HEADS)},
               **{f"beh_frac_{k}": float(beh[k]) if rolled else nan for k in range(N_HEADS)}}
        hist.append(row)
        if not selecting:
            continue
        key = (row["val_greedy_mae"], row["val_exp_mae"])
        if best_state is None or key < best:
            best, best_state, bad = key, copy.deepcopy(policy.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.router_patience:
                break
    if best_state is not None:  # None only if training ended inside the exploration window
        policy.load_state_dict(best_state)
    return policy, hist


# ---------------------------------------------------------------- gradient check

def _flat_grad(loss, params):
    """Unused params (e.g. the state embeddings under router_state_fill="zeros") get a zero gradient."""
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, gs)])


def grad_check(policy, data, idx, Ms=(8, 64, 512, 4096), reps=20, seed=0, eps=0.0):
    """Compare averaged (IS-)RLOO gradients (beta = 0) with the exact gradient at the current theta."""
    params = [p for p in policy.parameters() if p.requires_grad]
    g_ex = _flat_grad(exact_loss(policy, data, idx), params)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for M in Ms:
        G = torch.stack([_flat_grad(rloo_loss(policy, data, idx, M, 0.0, None, gen, eps=eps)[0], params)
                         for _ in range(reps)])
        gm = G.mean(0)
        rows.append({"M": int(M),
                     "cos": float(F.cosine_similarity(gm, g_ex, dim=0)),
                     "rel_err": float((gm - g_ex).norm() / g_ex.norm().clamp_min(1e-12)),
                     "single_cos": float(F.cosine_similarity(G, g_ex[None], dim=1).mean())})
    slope = float(np.polyfit(np.log([r["M"] for r in rows]), np.log([r["rel_err"] for r in rows]), 1)[0]) \
        if len(rows) > 1 else float("nan")
    passed = bool(rows[-1]["cos"] > 0.99 and (len(rows) == 1 or -0.8 < slope < -0.3))
    return {"rows": rows, "slope": slope, "passed": passed, "eps": eps, "exact_grad_norm": float(g_ex.norm())}
