"""Stage A (base model), Stage B (WTA heads 1 and 2), and the out-of-fold builder for the router."""
import copy

import numpy as np
import torch
import torch.nn as nn

from .losses import CBAsymLoss
from .models import BaseModel, Cascade, make_head, parse_arch
from .utils import batches, to_t


def freeze(module):
    for p in module.parameters():
        p.requires_grad_(False)
    return module.eval()


# ---------------------------------------------------------------- Stage A

def stage_a_loss(cfg, cb_loss, y_sd):
    """Per-sample Stage A loss. cb_asym = the class-balanced loss (original); mse / l1 = plain, unweighted."""
    if cfg.base_loss == "cb_asym":
        return cb_loss
    if cfg.base_loss == "mse":
        return lambda yhat, y: ((yhat - y) / y_sd) ** 2
    if cfg.base_loss == "l1":
        return lambda yhat, y: (yhat - y).abs()
    raise ValueError(f"unknown base_loss {cfg.base_loss!r}; expected 'cb_asym' | 'mse' | 'l1'")


def train_stage_a(Xtr, ytr, Xva, yva, cfg, seed):
    """Backbone + head 0, early stopping on val loss (--base_loss). Returns a frozen model and the
    class-balanced loss -- always CBAsymLoss, since Stage B and the router use it whatever --base_loss is."""
    dev = cfg.device
    Xtr, ytr, Xva, yva = (to_t(a, dev) for a in (Xtr, ytr, Xva, yva))
    torch.manual_seed(seed)
    y_sd = ytr.std().clamp_min(1e-6)
    model = BaseModel(Xtr.shape[1], parse_arch(cfg.base_arch), Xtr.mean(0), Xtr.std(0).clamp_min(1e-6),
                      ytr.mean(), y_sd, dropout=cfg.base_dropout).to(dev)
    loss_fn = CBAsymLoss(ytr, cfg.tau, cfg.omega, cfg.R)
    fit_loss = stage_a_loss(cfg, loss_fn, y_sd)
    optim = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}.get(cfg.base_optim)
    if optim is None:
        raise ValueError(f"unknown base_optim {cfg.base_optim!r}; expected 'adam' | 'adamw'")
    opt = optim(model.parameters(), lr=cfg.base_lr, weight_decay=cfg.base_wd)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, log = float("inf"), copy.deepcopy(model.state_dict()), 0, []
    for ep in range(cfg.base_epochs):
        model.train()
        for idx in batches(len(ytr), cfg.base_bs, gen):
            idx = idx.to(dev)
            loss = fit_loss(model(Xtr[idx]), ytr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            yh = model(Xva)
            v = fit_loss(yh, yva).mean().item()
            log.append({"epoch": ep + 1, "val_loss": v, "val_mae": (yh - yva).abs().mean().item()})
        if v < best:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.base_patience:
                break
    model.load_state_dict(best_state)
    return freeze(model), loss_fn, log


# ---------------------------------------------------------------- Stage B

def make_heads(base, cfg, seed):
    torch.manual_seed(seed)
    heads = nn.ModuleList([make_head(cfg.head_arch, base.z_dim, cfg.head_hidden) for _ in range(2)])
    if cfg.head_init == "copy_noise":
        g = torch.Generator().manual_seed(seed)
        w0, b0 = base.head0.weight.detach().cpu(), base.head0.bias.detach().cpu()

        def noise():
            return (torch.randn(w0.shape, generator=g) * cfg.head_noise,
                    torch.randn(b0.shape, generator=g) * cfg.head_noise)

        nw, nb = noise()
        for k, h in enumerate(heads):
            if k == 1:
                nw, nb = (-nw, -nb) if cfg.antithetic else noise()
            with torch.no_grad():
                h.linear.weight.copy_(w0 + nw)
                h.linear.bias.copy_(b0 + nb)
    elif cfg.head_init != "random":
        raise ValueError(f"unknown head_init {cfg.head_init!r}")
    return heads.to(cfg.device)


def misclassified(yh0, y, cfg):
    side = (yh0 < cfg.tau) != (y < cfg.tau)
    far = (yh0 - y).abs() > cfg.miscls_days
    return {"side": side, "days": far, "either": side | far}[cfg.miscls_rule]


def canonicalise(heads, Z, log):
    """Head labels 1/2 are arbitrary per run; fix them (head 1 = lower mean prediction) so folds agree."""
    with torch.no_grad():
        m = [h(Z).mean().item() for h in heads]
    log["swapped"] = m[0] > m[1]
    if log["swapped"]:
        heads = nn.ModuleList([heads[1], heads[0]])
        log["win_frac"] = [[a, c, b] for a, b, c in log["win_frac"]]
    return heads, log


def train_stage_b(base, loss_fn, Xtr, ytr, Xva, yva, cfg, seed):
    """Heads 1, 2 on frozen Z, relaxed winner-take-all against frozen head 0.
    Early stopping on val oracle MAE over {0, 1, 2}. Returns frozen heads and a log with per-epoch win fractions."""
    dev = cfg.device
    Xtr, ytr, Xva, yva = (to_t(a, dev) for a in (Xtr, ytr, Xva, yva))
    with torch.no_grad():
        Ztr, Zva = base.embed(Xtr), base.embed(Xva)
        yh0_tr, yh0_va = base.to_days(base.head0(Ztr)), base.to_days(base.head0(Zva))
        L0 = loss_fn(yh0_tr, ytr)

    rows = torch.arange(len(ytr), device=dev)
    if cfg.train_on == "misclassified":
        mask = misclassified(yh0_tr, ytr, cfg)
        if int(mask.sum()) >= 10:
            rows = rows[mask]
        else:
            print(f"[stage B] only {int(mask.sum())} misclassified rows; training on all rows")
    elif cfg.train_on != "all":
        raise ValueError(f"unknown train_on {cfg.train_on!r}")

    heads = make_heads(base, cfg, seed)
    opt = torch.optim.Adam(heads.parameters(), lr=cfg.heads_lr, weight_decay=cfg.heads_wd)
    gen = torch.Generator().manual_seed(seed)
    eps = cfg.eps_wta

    def val_oracle_mae():
        with torch.no_grad():
            yh = torch.stack([yh0_va] + [base.to_days(h(Zva)) for h in heads], 1)
            return (yh - yva[:, None]).abs().min(1).values.mean().item()

    best, best_state, bad = float("inf"), copy.deepcopy(heads.state_dict()), 0
    log = {"win_frac": [], "val_oracle_mae": [], "n_rows": int(len(rows))}
    for ep in range(cfg.heads_epochs):
        heads.train()
        wins = torch.zeros(3)
        for b in batches(len(rows), cfg.heads_bs, gen):
            i = rows[b.to(dev)]
            L = torch.stack([L0[i]] + [loss_fn(base.to_days(h(Ztr[i])), ytr[i]) for h in heads], 1)
            win = L.detach().argmin(1)
            W = torch.full_like(L, eps / 2)
            W[torch.arange(len(i), device=dev), win] = 1 - eps
            loss = (W[:, 1:] * L[:, 1:]).mean(0).sum()  # head 0 is frozen: no term for it
            opt.zero_grad()
            loss.backward()
            opt.step()
            wins += torch.bincount(win.cpu(), minlength=3).float()
        heads.eval()
        log["win_frac"].append((wins / wins.sum()).tolist())
        v = val_oracle_mae()
        log["val_oracle_mae"].append(v)
        if v < best:
            best, best_state, bad = v, copy.deepcopy(heads.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.heads_patience:
                break
    heads.load_state_dict(best_state)
    if cfg.canon_heads:
        heads, log = canonicalise(heads, Ztr, log)
    return freeze(heads), log


# ---------------------------------------------------------------- out-of-fold data

def stratified_kfold(y, k, tau, seed):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for cls in (y < tau, y >= tau):
        idx = np.flatnonzero(cls)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def build_cascade_data(splits, cfg, seed):
    """Stage A + B per fold -> out-of-fold Z / YHAT on train; Stage A + B on the full train split -> val / test.

    Note: each fold has its own backbone, so OOF Z coordinates are not aligned across folds or with the
    full-train backbone used for val/test. --router_ctx x avoids that if it turns out to matter.
    """
    say = print if cfg.verbose else (lambda *a, **k: None)
    dev = cfg.device
    Xtr, ytr = splits["X_train"], splits["y_train"]
    Xva, yva = splits["X_val"], splits["y_val"]
    Xte, yte = splits["X_test"], splits["y_test"]
    fold = stratified_kfold(ytr, cfg.k_folds, cfg.tau, seed)
    n = len(ytr)
    Z_oof = YH_oof = None
    fold_logs = []
    for k in range(cfg.k_folds):
        tr, ho = fold != k, fold == k
        s = seed * 100 + k
        base, loss_fn, logA = train_stage_a(Xtr[tr], ytr[tr], Xva, yva, cfg, s)
        heads, logB = train_stage_b(base, loss_fn, Xtr[tr], ytr[tr], Xva, yva, cfg, s)
        Z, YH = Cascade(base, heads).predict(to_t(Xtr[ho], dev))
        if Z_oof is None:
            Z_oof = np.zeros((n, Z.shape[1]), np.float32)
            YH_oof = np.zeros((n, 3), np.float32)
        Z_oof[ho], YH_oof[ho] = Z.cpu().numpy(), YH.cpu().numpy()
        fold_logs.append({"fold": k, "stageA": logA, "stageB": logB})
        say(f"[seed {seed}] fold {k}: stage A {len(logA)} ep, stage B {len(logB['win_frac'])} ep, "
            f"final win frac {np.round(logB['win_frac'][-1], 3).tolist() if logB['win_frac'] else None}")

    base, loss_fn, logA = train_stage_a(Xtr, ytr, Xva, yva, cfg, seed * 100 + 99)
    heads, logB = train_stage_b(base, loss_fn, Xtr, ytr, Xva, yva, cfg, seed * 100 + 99)
    casc = Cascade(base, heads)
    say(f"[seed {seed}] full train: stage A {len(logA)} ep, stage B {len(logB['win_frac'])} ep")

    out = {"cascade": casc, "loss_fn": loss_fn,
           "logs": {"stageA_full": logA, "stageB_full": logB, "folds": fold_logs}}
    for name, X, y in (("val", Xva, yva), ("test", Xte, yte)):
        Z, YH = casc.predict(to_t(X, dev))
        out[name] = {"X": X, "Z": Z.cpu().numpy(), "YH": YH.cpu().numpy(), "Y": y}
    # WTA assignment of each train row = argmin of the Stage B loss under the full-train heads
    _, YH_full = casc.predict(to_t(Xtr, dev))
    y_t = to_t(ytr, dev)
    L = torch.stack([loss_fn(YH_full[:, k], y_t) for k in range(3)], 1)
    out["train"] = {"X": Xtr, "Z": Z_oof, "YH": YH_oof, "Y": ytr, "fold": fold, "wta": L.argmin(1).cpu().numpy()}
    return out
